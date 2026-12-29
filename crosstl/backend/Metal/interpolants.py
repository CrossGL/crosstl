"""Metal's pull-model interpolation, ``interpolant<T, P>``, as CrossGL's functions that interpolate again.

A fragment function's input may be declared as an *interpolant* (MSL 4, sections 2.18 and 6.12), whose value its
methods read at a place of the function's choosing::

    struct In { interpolant<float2, interpolation::perspective> uv [[user(uv)]]; };
    in.uv.interpolate_at_sample(2)            interpolateAtSample(in.uv, 2)
    in.uv.interpolate_at_centroid()           interpolateAtCentroid(in.uv)
    in.uv.interpolate_at_center()             interpolateAtOffset(in.uv, float2(0))
    in.uv.interpolate_at_offset(at)           interpolateAtOffset(in.uv, at - 0.5)

:func:`interpolate_inputs_again` declares the member as a ``T``. Metal counts the offset from the upper left corner of
the pixel and CrossGL from its center, as GLSL and SPIR-V do.
"""

from __future__ import annotations

import re
from typing import Any

from .external_functions import iterate_nodes
from .MetalAst import (
    ArrayAccessNode,
    AssignmentNode,
    AttributeNode,
    BinaryOpNode,
    FunctionCallNode,
    MemberAccessNode,
    MethodCallNode,
    UnaryOpNode,
)
from .program_contexts import replace_nodes

__all__ = ["MetalInterpolantError", "interpolate_inputs_again"]

_INTERPOLANT = re.compile(
    r"(?:(?:::)?\s*metal\s*::\s*)?interpolant\s*<\s*(?P<type>[^,]+?)\s*,"
    r"\s*(?:[\w\s]*::\s*)*(?P<mode>perspective|no_perspective)\s*>"
)
_METHODS = {
    "interpolate_at_center": 0,
    "interpolate_at_centroid": 0,
    "interpolate_at_offset": 1,
    "interpolate_at_sample": 1,
}


class MetalInterpolantError(ValueError):
    """A use of an interpolant other than a call of one of its methods on a member of a fragment's input."""

    project_diagnostic_code = "project.translate.metal-interpolant"
    missing_capabilities = ("metal.interpolant",)


def _interpolated(vtype: Any) -> tuple[str, bool] | None:
    """The type that an interpolant type yields, and whether it is interpolated without perspective."""
    match = _INTERPOLANT.fullmatch(str(vtype or "").strip())
    return match and (match["type"], match["mode"] == "no_perspective")


def _pass_by_value(functions: list[Any], holders: set[str]) -> None:
    """Pass the structures ``holders`` by value: Metal cannot copy an interpolant, so functions take a reference."""
    passed = [
        (function, parameter)
        for function in functions
        for parameter in function.params or []
        if str(parameter.vtype).endswith("&")
        and str(parameter.vtype).rstrip("& ") in holders
    ]
    for function, parameter in passed:
        for node in iterate_nodes(function.body):
            if isinstance(node, (AssignmentNode, UnaryOpNode)):
                written = getattr(node, "left", getattr(node, "operand", None))
                if _root_name(written) == parameter.name:
                    return
    for _function, parameter in passed:
        parameter.vtype = str(parameter.vtype).rstrip("& ")
        parameter.qualifiers = []
        parameter.pointee_qualifiers = []


def _root_name(node: Any) -> str | None:
    while isinstance(node, (MemberAccessNode, ArrayAccessNode)):
        node = node.object if isinstance(node, MemberAccessNode) else node.array
    return getattr(node, "name", None)


def interpolate_inputs_again(ast: Any) -> None:
    """Rewrite the interpolants of ``ast`` and the calls of their methods."""
    members: dict[str, str] = {}
    others: set[str] = set()
    holders: set[str] = set()
    for struct in getattr(ast, "structs", None) or []:
        for member in getattr(struct, "members", None) or []:
            found = _interpolated(getattr(member, "vtype", None))
            if str(getattr(member, "vtype", None)) in holders:
                holders.add(struct.name)
            if found is None:
                others.add(getattr(member, "name", None))
                continue
            holders.add(struct.name)
            member.vtype, flat = found
            if flat:
                member.attributes = [
                    *(member.attributes or []),
                    AttributeNode("center_no_perspective"),
                ]
            members[member.name] = member.vtype
    if not members:
        return
    _pass_by_value(ast.functions or [], holders)
    called = set()

    def interpolate(node):
        if not isinstance(node, MethodCallNode) or node.method not in _METHODS:
            return None
        value = node.object
        if not isinstance(value, MemberAccessNode) or value.member not in members:
            raise MetalInterpolantError(
                f"Metal '{node.method}' is called on something other than a member of the fragment function's input"
            )
        if len(node.args or []) != _METHODS[node.method]:
            raise MetalInterpolantError(
                f"Metal '{node.method}' takes {_METHODS[node.method]} arguments, not {len(node.args or [])}"
            )
        called.add(id(value))
        kind = members[value.member]
        if node.method == "interpolate_at_sample":
            call = FunctionCallNode(
                "interpolateAtSample", [value, FunctionCallNode("int", node.args)]
            )
        elif node.method == "interpolate_at_centroid":
            call = FunctionCallNode("interpolateAtCentroid", [value])
        else:
            offset = (
                BinaryOpNode(FunctionCallNode("float2", node.args), "-", "0.5")
                if node.args
                else FunctionCallNode("float2", ["0.0"])
            )
            call = FunctionCallNode("interpolateAtOffset", [value, offset])
        # The conversion states the type for ``auto`` and overloads.
        return FunctionCallNode(kind, [call])

    replace_nodes(ast.functions, interpolate)
    for function in ast.functions or []:
        for node in iterate_nodes([function.params, function.body]):
            if (
                isinstance(node, MemberAccessNode)
                and node.member in set(members) - others
                and id(node) not in called
            ) or "interpolant<" in str(getattr(node, "vtype", None) or "").replace(
                " ", ""
            ):
                raise MetalInterpolantError(
                    f"Metal function '{function.name}' uses an interpolant in another way than through its methods"
                )
