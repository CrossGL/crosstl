"""Metal's per-vertex inputs, ``vertex_value<T>``, as CrossGL's arrays of the values at the three vertices.

A fragment function may take an input as a *vertex value* (MSL 4 section 2.19), the value that each vertex of the
triangle wrote, before interpolation::

    struct In { vertex_value<float3> colour [[user(colour)]]; };
    in.colour.get(vertex_index::second)       in.colour[1]

:func:`read_vertex_values` declares such a member, parameter or variable as an array of three, a member as ``pervertex``
too, and an enumerator of ``vertex_index`` as its number.
"""

from __future__ import annotations

import re
from typing import Any

from .external_functions import iterate_nodes
from .MetalAst import (
    ArrayAccessNode,
    AttributeNode,
    FunctionCallNode,
    MemberAccessNode,
    MethodCallNode,
    VariableNode,
)
from .program_contexts import replace_nodes

__all__ = ["MetalVertexValueError", "read_vertex_values"]

_METAL = r"(?:(?:::\s*)?metal\s*::\s*)?"
_VALUE = re.compile(
    rf"\s*(?:const\s+)?{_METAL}vertex_value\s*<\s*(?P<type>[^<>]+?)\s*>\s*(?:const\s*)?&?\s*"
)
_INDEX = re.compile(rf"\s*(?:const\s+)?{_METAL}vertex_index\s*(?:const\s*)?")
_VERTEX = re.compile(rf"\s*{_METAL}vertex_index\s*::\s*(first|second|third)\s*")
_VERTICES = ("first", "second", "third")


class MetalVertexValueError(ValueError):
    """A use of a vertex value that an array of three has no form for."""

    project_diagnostic_code = "project.translate.metal-vertex-value"
    missing_capabilities = ("metal.vertex-value",)


def read_vertex_values(ast: Any) -> None:
    """Rewrite the vertex values of ``ast``, the calls of their ``get`` and the vertex numbers."""
    functions = getattr(ast, "functions", None) or []
    members = {}
    for struct in getattr(ast, "structs", None) or []:
        for member in getattr(struct, "members", None) or []:
            if _declare_array(member):
                member.attributes = [
                    *(member.attributes or []),
                    AttributeNode("pervertex"),
                ]
                members[member.name] = member.vtype
    for function in functions:
        _read_function(function, members)


def _declare_array(node: Any) -> bool:
    """Declare the vertex value ``node`` as an array; whether it is one."""
    value = _VALUE.fullmatch(str(getattr(node, "vtype", None) or ""))
    if value is None:
        return False
    if node.array_sizes:
        raise MetalVertexValueError(
            f"'{node.name}' is an array of Metal vertex values; declare one input for each element"
        )
    node.vtype, node.array_sizes = value["type"], ["3"]
    return True


def _read_function(function: Any, members: dict[str, str]) -> None:
    values, numbers = {}, False
    for node in iterate_nodes(
        [function.params or [], function.body or []], stable_lists=True
    ):
        if not isinstance(node, VariableNode):
            continue
        if not node.vtype:
            numbers = numbers or bool(_VERTEX.fullmatch(str(node.name)))
        elif _declare_array(node):
            if any(node is parameter for parameter in function.params or []):
                # An array parameter without ``const`` could be written, and a vertex value cannot.
                node.qualifiers = ["const"]
            values[node.name] = node.vtype
        elif _INDEX.fullmatch(str(node.vtype)):
            node.vtype, numbers = "int", True
    if not values and not numbers and not members:
        return

    def kind(node: Any) -> str | None:
        """The type of the elements if ``node`` names a vertex value."""
        if isinstance(node, MemberAccessNode):
            return members.get(node.member)
        return values.get(node.name) if isinstance(node, VariableNode) else None

    def read(node: Any) -> Any:
        if isinstance(node, MethodCallNode) and node.method == "get":
            if len(node.args or []) == 1 and kind(node.object):
                number = _number(node.args[0])
                if number is not node.args[0] and str(number.args[0]).isdigit():
                    number = number.args[0]
                return ArrayAccessNode(node.object, number)
        elif isinstance(node, (FunctionCallNode, VariableNode)):
            number = _number(node)
            return None if number is node else number
        return None

    replace_nodes(function.body or [], read)


def _number(node: Any) -> Any:
    """The vertex number that the ``vertex_index`` ``node`` stands for."""
    if isinstance(node, VariableNode) and not node.vtype:
        vertex = _VERTEX.fullmatch(str(node.name))
        if vertex is None:
            return node
        return FunctionCallNode("int", [str(_VERTICES.index(vertex[1]))])
    if isinstance(node, FunctionCallNode) and _INDEX.fullmatch(str(node.name)):
        return FunctionCallNode("int", node.args)
    return node
