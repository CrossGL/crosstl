"""``static __device__`` and ``extern`` device variables declared inside CUDA and HIP functions.

A variable that a function declares ``static`` in a device memory space is one object for the whole program (CUDA C++
Programming Guide, "Static Variables inside Function"; C++17 [basic.stc.static]), and a block-scope ``extern``
declaration names a variable of the program ([basic.link]). CrossGL declares both outside functions, so
:func:`hoist_static_locals` rewrites them before the program is written:

- ``static __device__ int hits;`` becomes the program's ``__device__`` variable ``hits``, or ``f_hits`` when the
  program already has that name, and imports as every namespace-scope ``__device__`` variable does. It starts at zero.
- ``extern __constant__ float scale;`` disappears when the program declares ``scale``, and becomes that declaration
  when another file does.

A ``static __constant__`` local cannot be written by device code or named by the host, so the importers keep it in the
function as a constant.
"""

from __future__ import annotations

from ..common_ast import ASTNode
from .keyword_renames import source_identifier_names
from .local_memory_spaces import STATIC_STORAGE_MEMORY_SPACES

__all__ = ["hoist_static_locals", "hoist_static_locals_of_statements"]

# The fields of a node whose text is not an expression.
_OTHER_TEXT = frozenset(
    {"name", "vtype", "return_type", "member", "op", "operator", "operation", "linkage"}
)


def hoist_static_locals(program, functions, variables, add, refuse) -> None:
    """Give the static and ``extern`` device variables of ``functions`` their storage.

    ``variables`` are the namespace-scope variables of ``program``. ``add(variable, function)`` declares
    another one that ``function`` uses, and ``refuse`` reports a declaration that cannot be moved.
    """
    declared = {variable.name for variable in variables}
    moves = [(function, list(_moved_declarations(function))) for function in functions]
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
            qualifiers = set(node.qualifiers or [])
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
            if "extern" in qualifiers:
                if node.name not in declared:
                    node.qualifiers = [q for q in node.qualifiers if q != "extern"]
                    add(node, function)
                    declared.add(node.name)
                continue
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


def _moved_declarations(function):
    for owner in _lists(function):
        for node in list(owner):
            if not isinstance(node, ASTNode) or not hasattr(node, "vtype"):
                continue
            qualifiers = set(getattr(node, "qualifiers", None) or [])
            if not qualifiers & set(STATIC_STORAGE_MEMORY_SPACES):
                continue
            if "extern" in qualifiers or (
                "static" in qualifiers and "__constant__" not in qualifiers
            ):
                yield owner, node


def _nodes(root):
    """Every node and list under ``root``, once."""
    pending, seen = [root], set()
    while pending:
        current = pending.pop()
        if isinstance(current, tuple):
            pending.extend(current)
            continue
        if not isinstance(current, (ASTNode, list)) or id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        pending.extend(current if isinstance(current, list) else vars(current).values())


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


def _texts(root):
    """``(owner, key, text)`` of each expression that ``root`` keeps as text."""
    for node in _nodes(root):
        items = enumerate(node) if isinstance(node, list) else vars(node).items()
        for key, value in list(items):
            if isinstance(value, str) and key not in _OTHER_TEXT:
                yield node, key, value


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
