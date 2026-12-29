"""``static __device__`` variables declared inside CUDA and HIP functions.

A variable that a function declares ``static`` in a device memory space is one object for the whole program (CUDA C++
Programming Guide, "Static Variables inside Function"; C++17 [basic.stc.static]). CrossGL declares such a variable
outside functions, so :func:`hoist_static_locals` rewrites ``static __device__ int hits;`` before the program is
written: it becomes the program's ``__device__`` variable ``hits``, or ``f_hits`` when the program already has that
name, and imports as every namespace-scope ``__device__`` variable does. It starts at zero.

Without a memory space, ``static int hits;`` in device code is in ``__device__`` memory too (the same section of the
guide), so it moves as well. One that has an initializer and that its function only reads stays a local variable: every
call sees the same value either way, and some targets have no program-scope device memory.

A ``static __constant__`` local cannot be written by device code or named by the host, so the importers keep it in the
function as a constant.
"""

from __future__ import annotations

import re

from ..common_ast import ASTNode
from .keyword_renames import source_identifier_names
from .local_memory_spaces import STATIC_STORAGE_MEMORY_SPACES
from .object_writes import may_change
from .object_writes import nodes as _nodes
from .object_writes import texts as _texts

__all__ = ["hoist_static_locals", "hoist_static_locals_of_statements"]

_DEVICE_FUNCTION = frozenset({"__global__", "__device__"})
_WORD = re.compile(r"\w+")


def hoist_static_locals(program, functions, variables, add, refuse) -> None:
    """Give the static device variables of ``functions`` their storage.

    ``variables`` are the namespace-scope variables of ``program``. ``add(variable, function)`` declares
    another one that ``function`` uses, and ``refuse`` reports a declaration that cannot be moved.
    """
    declared = {variable.name for variable in variables}
    structures = [
        item
        for name in ("structs", "statements")
        for item in getattr(program, name, None) or []
        if hasattr(item, "members")
    ]
    moves = [
        (function, list(_moved_declarations(function, functions, structures)))
        for function in functions
    ]
    if not any(moved for _function, moved in moves):
        return
    taken = set(source_identifier_names(program))
    clashes = {
        id(node)
        for function, moved in moves
        for _owner, node in moved
        if node.name in declared or _used_elsewhere(functions, function, node.name)
    }
    for function, moved in moves:
        for owner, node in moved:
            if _declarations_of(function, node.name) != 1:
                refuse(
                    f"'{node.name}' is declared more than once in the function '{function.name}', once with static "
                    "storage in device memory; give each declaration its own name"
                )
                continue
            if getattr(function, "template_parameters", None):
                refuse(
                    f"the function template '{function.name}' declares '{node.name}' with static storage in device "
                    "memory, one variable for each instance; declare it at namespace scope"
                )
                continue
            del owner[_index(owner, node)]
            name = node.name
            if id(node) in clashes:
                name = f"{function.name}_{node.name}"
                while name in taken:
                    name += "_"
                _rename(function, node.name, name)
            node.name = name
            taken.add(name)
            declared.add(name)
            node.qualifiers = [q for q in node.qualifiers if q != "static"]
            add(node, function)


def hoist_static_locals_of_statements(program, refuse) -> None:
    """:func:`hoist_static_locals` for a HIP program, which keeps its declarations in one list, in source order."""
    statements = program.statements
    hoist_static_locals(
        program,
        [item for item in statements if getattr(item, "body", None) is not None],
        [item for item in statements if hasattr(item, "vtype")],
        lambda variable, function: statements.insert(
            statements.index(function), variable
        ),
        refuse,
    )


def _index(items, wanted) -> int:
    return next(index for index, item in enumerate(items) if item is wanted)


def _moved_declarations(function, functions, structures):
    device = _DEVICE_FUNCTION & set(getattr(function, "qualifiers", None) or [])
    for owner in _lists(function):
        for node in list(owner):
            if not isinstance(node, ASTNode) or not hasattr(node, "vtype"):
                continue
            qualifiers = set(getattr(node, "qualifiers", None) or [])
            if (
                device
                and _is_implicit_device_variable(node, qualifiers)
                and _needs_storage(function, node, functions, structures)
            ):
                node.qualifiers = [*node.qualifiers, "__device__"]
                yield owner, node
                continue
            if not qualifiers & set(STATIC_STORAGE_MEMORY_SPACES):
                continue
            if "static" in qualifiers and "__constant__" not in qualifiers:
                yield owner, node


def _is_implicit_device_variable(node, qualifiers) -> bool:
    """Whether ``node`` is a ``static`` variable without a memory space that is not a constant."""
    if "static" not in qualifiers or qualifiers & {
        *STATIC_STORAGE_MEMORY_SPACES,
        "__shared__",
        "const",
        "constexpr",
    }:
        return False
    # ``const int*`` points at constants and may itself change; ``int* const`` may not.
    return "const" not in _WORD.findall(str(node.vtype).rpartition("*")[2])


def _needs_storage(function, node, functions, structures) -> bool:
    if node.value is None:
        return any(
            node.name in _WORD.findall(text)
            for _owner, _key, text in _texts(function.body)
        )
    return may_change(function, node, functions, structures)


def _lists(function):
    return [item for item in _nodes(function.body) if isinstance(item, list)]


def _declarations_of(function, name) -> int:
    """How many parameters and local variables of ``function`` are called ``name``."""
    return sum(
        isinstance(node, ASTNode)
        and hasattr(node, "vtype")
        and getattr(node, "name", None) == name
        for node in _nodes(function)
    )


def _used_elsewhere(functions, function, name) -> bool:
    return any(
        text == name
        for other in functions
        if other is not function
        for _owner, _key, text in _texts(other)
    ) or any(_declarations_of(o, name) for o in functions if o is not function)


def _rename(function, name, wanted):
    for owner, key, text in _texts(function.body):
        if text != name:
            continue
        if isinstance(owner, list):
            owner[key] = wanted
        else:
            setattr(owner, key, wanted)
