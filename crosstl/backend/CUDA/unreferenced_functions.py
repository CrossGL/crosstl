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

Only a program that defines a kernel is pruned; one without a kernel is a library, and every function stays. A kernel
template with internal linkage (``template <...> static __global__``) that the unit neither launches nor instantiates
goes too, as llama.cpp's header of matrix products leaves one in the file that only quantizes, unless every kernel is
such a template. A structure template that nothing names is instantiated nowhere, so it goes with its member functions.
A function with external linkage (a plain ``__device__`` or ``__host__`` function) always stays, because another
unit can call it, and so does an operator or conversion function, which a use need not name. Uses are counted by
name, so every overload stays unless all uses are direct calls on records with one exact reference overload.
Taking an address, passing a name as a template argument or reading an unknown argument keeps the full set. A function that launches a kernel runs on the host
(:mod:`.host_functions`), so of what it names only the launched kernels and their template arguments count.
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
from .template_instances import TypeReader

__all__ = ["drop_unreferenced_functions"]

# A function whose definition C++ emits only where the unit uses it.
_USE_EMITTED_QUALIFIERS = frozenset(
    {"inline", "__inline__", "__forceinline__", "constexpr", "consteval", "static"}
)
_IDENTIFIER = re.compile(r"[A-Za-z_]\w*")
# The top-level lists of the CUDA program node and of the HIP program node.
_PROGRAM_LISTS = ("functions", "kernels", "structs", "statements")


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
    template = bool(
        getattr(function, "template_parameters", None)
        or getattr(function, "generics", None)
    )
    if _is_kernel(function):
        return template and "static" in _qualifiers(function)
    return template or bool(_qualifiers(function) & _USE_EMITTED_QUALIFIERS)


def _is_plain_name(name) -> bool:
    """Whether a use of the function spells its name: not an operator, a conversion or a qualified name."""
    return (
        isinstance(name, str)
        and _IDENTIFIER.fullmatch(name) is not None
        and not name.startswith("operator")
    )


def _is_candidate(item) -> bool:
    """Whether ``item`` is left out of the program unless something names it."""
    if isinstance(item, FunctionNode):
        return _is_plain_name(getattr(item, "name", None)) and _is_use_emitted(item)
    return isinstance(item, StructNode) and bool(template_parameters(item))


def _called(item) -> str:
    """The name that a use of ``item`` spells: ``traits`` for the specialization ``traits<T, 4>``."""
    return str(item.name).partition("<")[0].strip()


def _names_in(node, skip_name_of=None, selected=None) -> set[str]:
    """Every identifier a string under ``node`` spells; ``skip_name_of`` keeps that function's own name out."""
    texts: set[str] = set()
    seen: set[int] = set()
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


def drop_unreferenced_functions(program) -> None:
    """Remove, in place, the use-emitted functions of ``program`` that no kernel or kept declaration reaches."""
    items = list(_program_items(program))
    kernels = {
        id(item)
        for item in items
        if isinstance(item, FunctionNode) and _is_kernel(item)
    }
    if not kernels:
        return
    candidates = [item for item in items if _is_candidate(item)]
    dropped = _unreached(program, candidates)
    if kernels <= dropped:
        # Every kernel is a template for another file to launch: they all stay, with what they call.
        dropped = _unreached(
            program, [item for item in candidates if id(item) not in kernels]
        )
    if not dropped:
        return
    for attribute in _PROGRAM_LISTS:
        value = getattr(program, attribute, None)
        if isinstance(value, list):
            value[:] = [item for item in value if id(item) not in dropped]


def _unreached(program, candidates) -> set[int]:
    """The ids of the ``candidates`` that nothing else in ``program`` names, directly or through another one."""
    if not candidates:
        return set()
    candidate_ids = {id(candidate) for candidate in candidates}
    host = host_functions(program)
    counts = Counter(item.name for item in candidates)
    overloaded = {name for name, count in counts.items() if count > 1}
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
    for attribute, value in vars(program).items():
        if attribute in _PROGRAM_LISTS and isinstance(value, list):
            for item in value:
                if id(item) not in candidate_ids and id(item) not in host:
                    live_names |= _names_in(item, selected=resolve)
        else:
            live_names |= _names_in(value)
    live: set[int] = set()
    changed = True
    while changed:
        changed = False
        for candidate in candidates:
            if id(candidate) in live or (
                _called(candidate) not in live_names and id(candidate) not in exact
            ):
                continue
            live.add(id(candidate))
            live_names |= _names_in(candidate, skip_name_of=candidate, selected=resolve)
            changed = True
    return candidate_ids - live
