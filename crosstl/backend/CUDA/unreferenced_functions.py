"""Drop the inline, internal and template device functions that no kernel of a CUDA or HIP program reaches.

C++ emits an inline function, a function with internal linkage and a function template only where the translation
unit uses it: an inline function is defined in every unit that odr-uses it ([dcl.inline]/6), an internal-linkage
function cannot be named from another unit ([basic.link]/2), and a template is instantiated only when a use
requires it ([temp.inst]/4). So NVCC and hipcc generate no code for such a function that no kernel, no other kept
function and no namespace-scope declaration names, and an importer that leaves it out changes nothing the program
computes.

Headers rely on that. A header written for several architectures declares helpers over types or constructs that
only some kernels use, for example ``__nv_fp8_e4m3`` overloads in a header whose fp8 kernels are compiled only
for compute capability 8.9. Imported verbatim, such a helper makes every target refuse the whole program, although
no kernel of this unit evaluates it. :func:`drop_unreferenced_functions` removes those functions before the import
renders the program.

Only a program that defines a kernel is pruned; one without a kernel is a library, and every function stays.
A function with external linkage (a plain ``__device__`` or ``__host__`` function) always stays, because another
unit can call it, and so does an operator or conversion function, which a use need not name. Uses are counted by
name, so every overload stays unless all uses are direct calls on records with one exact reference overload.
Taking an address, passing a name as a template argument or reading an unknown argument keeps the full set. A function that launches a kernel runs on the host
(:mod:`.host_functions`), so only its launches matter for device helpers.

Once the unit has a concrete kernel, an uninstantiated static kernel template is like any other internal
template. A class template and its partial specializations can in turn name device functions, for example through
a table of function pointers. Count those declarations as a group by the primary name and follow their uses
only when the program reaches that name. Keep concrete kernels and records, including explicit specializations.
A static function defined inside a class is implicitly inline. Follow those functions from their uses too, before
their bodies become free functions in :mod:`.static_functions`. Keep every method with a name the program uses,
even if it names the method through an object or inherits it from another class.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterable

from ..common_ast import FunctionCallNode, FunctionNode, StructNode
from .CudaAst import CudaAsmNode
from .function_templates import template_parameters
from .host_functions import host_functions, launched_names
from .record_reference_calls import exact_record_overload
from .static_functions import is_static_function
from .template_instances import TypeReader

__all__ = ["drop_unreferenced_functions", "drop_unused_static_variants"]

# A function whose definition C++ emits only where the unit uses it.
_USE_EMITTED_QUALIFIERS = frozenset(
    {"inline", "__inline__", "__forceinline__", "constexpr", "consteval", "static"}
)
_IDENTIFIER = re.compile(r"[A-Za-z_]\w*")
# The top-level lists of the CUDA program node and of the HIP program node.
_PROGRAM_LISTS = ("functions", "kernels", "statements", "structs")


def _qualifiers(function) -> set[str]:
    return {
        qualifier
        for qualifier in getattr(function, "qualifiers", None) or []
        if isinstance(qualifier, str)
    }


def _is_kernel(function) -> bool:
    return type(function).__name__ == "KernelNode" or "__global__" in _qualifiers(
        function
    )


def _is_use_emitted(function) -> bool:
    """Whether C++ emits ``function`` only where its unit uses it."""
    if _is_kernel(function):
        return False
    if getattr(function, "template_parameters", None) or getattr(
        function, "generics", None
    ):
        return True
    return bool(_qualifiers(function) & _USE_EMITTED_QUALIFIERS)


def _is_plain_name(name) -> bool:
    """Whether a use of the function spells its name: not an operator, a conversion or a qualified name."""
    return (
        isinstance(name, str)
        and _IDENTIFIER.fullmatch(name) is not None
        and not name.startswith("operator")
    )


def _names_in(node, skip_name_of=None, selected=None, *, omit=()) -> set[str]:
    """Every identifier a string under ``node`` spells; ``skip_name_of`` keeps that function's own name out."""
    texts: set[str] = set()
    seen: set[int] = set(omit)
    pending: list[object] = [node]
    while pending:
        current = pending.pop()
        if isinstance(current, str):
            texts.add(str.__str__(current))
            continue
        if current is None or isinstance(current, (int, float, bool)):
            continue
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, dict):
            pending.extend(current.keys())
            pending.extend(current.values())
        elif isinstance(current, (list, tuple, set, frozenset)):
            pending.extend(current)
        elif hasattr(current, "__dict__"):
            for key, value in vars(current).items():
                if key == "name" and (
                    current is skip_name_of
                    or (
                        selected is not None
                        and isinstance(current, FunctionCallNode)
                        and selected(current, node)
                    )
                ):
                    continue
                if (
                    key == "template"
                    and isinstance(current, CudaAsmNode)
                    and isinstance(value, str)
                ):
                    # A PTX opcode such as mma.sync is not a call to a helper
                    # named mma. Keep all operand names, including call targets.
                    value = re.sub(r'^"\s*[A-Za-z_]\w*(?=\.[A-Za-z_])', "", value)
                if type(value) is str:
                    texts.add(value)
                elif value is not None:
                    pending.append(value)
    # Repeated operand and type spellings only need tokenizing once.
    return set(_IDENTIFIER.findall("\n".join(texts)))


def _program_items(program) -> Iterable[object]:
    for attribute in _PROGRAM_LISTS:
        yield from getattr(program, attribute, None) or []


def _dependent_name(item):
    """The primary name of an uninstantiated class or internal kernel template."""
    if not template_parameters(item):
        return None
    if isinstance(item, StructNode):
        return str(item.name).partition("<")[0].strip()
    if (
        isinstance(item, FunctionNode)
        and _is_kernel(item)
        and "static" in _qualifiers(item)
    ):
        return item.name
    return None


def _static_definitions(record):
    """An in-class static definition and the list its parser keeps it in."""
    # CUDA separates the static methods. HIP keeps them among the fields.
    for field in ("static_methods", "members"):
        members = getattr(record, field, None)
        if not isinstance(members, list):
            continue
        for method in members:
            if (
                is_static_function(method)
                and _is_plain_name(method.name)
                and not _is_kernel(method)
            ):
                yield method, members


def _follow_uses(candidates, live_names, resolve=None, exact=()):
    """Add transitive uses to ``live_names`` and return the ids of all declarations reached."""
    live: set[int] = set()
    changed = True
    while changed:
        changed = False
        for name, candidate in candidates:
            if id(candidate) in live or (
                name not in live_names and id(candidate) not in exact
            ):
                continue
            live.add(id(candidate))
            # A partial specialization can name another template in its arguments.
            skip = candidate if isinstance(candidate, FunctionNode) else None
            live_names |= _names_in(candidate, skip_name_of=skip, selected=resolve)
            changed = True
    return live


def drop_unreferenced_functions(program) -> None:
    """Remove, in place, the use-emitted declarations that no kernel or kept declaration reaches."""
    items = list(_program_items(program))
    kernels = [
        item for item in items if isinstance(item, FunctionNode) and _is_kernel(item)
    ]
    if not kernels:
        return
    concrete_kernel = any(
        item.body is not None and not template_parameters(item) for item in kernels
    )
    candidates = []
    dependent_names = set()
    member_lists, member_ids, member_names = {}, {}, set()
    counts = Counter()
    for item in items:
        if isinstance(item, FunctionNode) and _is_use_emitted(item):
            name = item.name
            if _is_plain_name(name):
                candidates.append((name, item))
                counts[name] += 1
        elif (
            concrete_kernel
            and isinstance(item, StructNode)
            and not template_parameters(item)
        ):
            for method, members in _static_definitions(item):
                candidates.append((method.name, method))
                member_lists[id(members)] = members
                member_ids.setdefault(id(item), set()).add(id(method))
                member_names.add(method.name)
        elif concrete_kernel:
            name = _dependent_name(item)
            if _is_plain_name(name):
                candidates.append((name, item))
                dependent_names.add(name)
    if not candidates:
        return
    candidate_ids = {id(item) for _, item in candidates}
    host = host_functions(program)
    # A call may name a static member and a free overload alike.
    overloaded = {name for name, count in counts.items() if count > 1} - member_names
    exact = set()
    types = None

    def selected(call, caller):
        nonlocal types
        if (
            not isinstance(caller, FunctionNode)
            or not isinstance(call.name, str)
            or call.name not in overloaded
        ):
            return False
        if types is None:
            types = TypeReader(program)
        target = exact_record_overload(call, caller, types)
        if target is None:
            return False
        exact.add(id(target))
        return True

    resolve = selected if overloaded else None
    live_names: set[str] = launched_names(host.values())
    dependent_names |= member_names
    if dependent_names and host:
        # Host code can take a kernel address through an inline wrapper. Follow
        # those calls for templates without making host-only helpers device roots.
        host_names = _names_in(list(host.values()))
        _follow_uses(candidates, host_names)
        live_names |= dependent_names & host_names
    for attribute, value in vars(program).items():
        if attribute in _PROGRAM_LISTS and isinstance(value, list):
            for item in value:
                if id(item) not in candidate_ids and id(item) not in host:
                    # A kept record needs its fields, not every method body.
                    omit = member_ids.get(id(item), ())
                    live_names |= _names_in(item, selected=resolve, omit=omit)
        elif attribute == "struct_method_names":
            # The parser remembers these declarations to diagnose unresolved calls.
            live_names |= _names_in(value) - member_names
        else:
            live_names |= _names_in(value)
    dropped = candidate_ids - _follow_uses(candidates, live_names, resolve, exact)
    if not dropped:
        return
    for members in member_lists.values():
        members[:] = [item for item in members if id(item) not in dropped]
    _discard(program, dropped)


def _discard(program, dropped):
    for attribute in _PROGRAM_LISTS:
        value = getattr(program, attribute, None)
        if isinstance(value, list):
            value[:] = [item for item in value if id(item) not in dropped]


def drop_unused_static_variants(program) -> None:
    """Drop unused variants of a static method once object calls name their exact receivers.

    Pruning before method resolution keeps every definition of a used member name. For
    example, reading one tile's coordinates also keeps the other tiles' coordinate
    functions. Revisit just these definitions and the helpers they can keep alive.
    """
    spellings: dict[str, set[str]] = {}
    metadata = {id(getattr(program, "struct_method_names", None))}
    for record in _program_items(program):
        aliases = getattr(record, "hoisted_static_functions", None)
        if not aliases:
            continue
        metadata.add(id(aliases))
        for name, spelling in aliases.items():
            spellings.setdefault(name, set()).add(spelling)
    originals = {
        spelling: name
        for name, variants in spellings.items()
        if len(variants) > 1
        for spelling in variants
    }
    if not originals:
        return

    functions = [
        item for item in _program_items(program) if isinstance(item, FunctionNode)
    ]
    if not any(
        _is_kernel(item) and item.body is not None and not template_parameters(item)
        for item in functions
    ):
        return
    candidates = [
        (item.name, item)
        for item in functions
        if _is_use_emitted(item) and _is_plain_name(item.name)
    ]
    affected = _follow_uses(candidates, set(originals))
    if not affected:
        return
    # Skip declaration tables. Every other use, even outside a kernel, keeps
    # its dependencies. A remaining original spelling (such as a method
    # address) can still refer to any of the variants.
    live_names = _names_in(program, omit=affected | metadata)
    variants = [(name, item) for name, item in candidates if id(item) in affected]
    uses = variants + [
        (originals[name], item) for name, item in variants if name in originals
    ]
    dropped = affected - _follow_uses(uses, live_names)
    if dropped:
        _discard(program, dropped)
