"""Which CrossGL program-scope variables hold private per-invocation state in Slang output.

As in HLSL, a Slang module variable without ``static`` is a uniform: slangc drops its initializer into the global
parameter block and refuses to assign it. CrossGL marks a private variable ``private``, ``static`` or ``thread``, but
the WGSL importer and handwritten CrossGL also declare one without a qualifier. Such a variable is private when it
has an initializer (:func:`.hlsl_initialized_globals.hlsl_initialized_private_global`), or when a function assigns it,
increments it or passes it to an ``out`` or ``inout`` parameter, which no uniform allows.
"""

from __future__ import annotations

from ..ast import (
    ArrayAccessNode,
    AssignmentNode,
    FunctionCallNode,
    IdentifierNode,
    MemberAccessNode,
    SwizzleNode,
    UnaryOpNode,
    VariableNode,
)
from .ast_walk import walk_ast_values
from .generic_function_utils import iter_function_nodes
from .hlsl_initialized_globals import hlsl_initialized_private_global

__all__ = ["slang_private_global", "written_global_names"]


def _root_name(place):
    while True:
        if isinstance(place, ArrayAccessNode):
            place = place.array_expr
        elif isinstance(place, MemberAccessNode):
            place = place.object_expr
        elif isinstance(place, SwizzleNode):
            place = place.vector_expr
        else:
            return place.name if isinstance(place, IdentifierNode) else None


def _written_positions(function):
    return [
        index
        for index, parameter in enumerate(getattr(function, "parameters", None) or [])
        if {"out", "inout"}
        & {str(value).lower() for value in getattr(parameter, "qualifiers", None) or []}
    ]


def _written_places(node, written_arguments):
    if isinstance(node, AssignmentNode):
        return [node.target]
    if isinstance(node, UnaryOpNode) and node.operator in ("++", "--"):
        return [node.operand]
    if isinstance(node, FunctionCallNode):
        positions = written_arguments.get(getattr(node.function, "name", None), ())
        return [node.arguments[i] for i in positions if i < len(node.arguments)]
    return []


def written_global_names(program):
    """The names of the program-scope variables a function of ``program`` writes."""
    functions = [
        function
        for function in iter_function_nodes(program)
        if getattr(function, "body", None) is not None
    ]
    written_arguments = {}
    for function in functions:
        written_arguments.setdefault(function.name, set()).update(
            _written_positions(function)
        )
    names = set()
    for function in functions:
        values = list(walk_ast_values(function.body))
        declared = {
            getattr(parameter, "name", None) for parameter in function.parameters or []
        } | {value.name for value in values if isinstance(value, VariableNode)}
        for value in values:
            for place in _written_places(value, written_arguments):
                name = _root_name(place)
                if name is not None and name not in declared:
                    names.add(name)
    return frozenset(names)


def slang_private_global(codegen, node):
    """Whether the program-scope variable ``node``, declared without a storage qualifier, is private state."""
    if hlsl_initialized_private_global(node, ""):
        return True
    return (
        not getattr(node, "qualifiers", None)
        and not getattr(node, "attributes", None)
        and getattr(node, "name", None) in codegen.slang_written_global_names
    )
