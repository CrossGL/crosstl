"""Slang's ``HitObject`` as CrossGL's ``dx::HitObject``.

CrossGL spells hit objects as HLSL Shader Model 6.9 does (:mod:`crosstl.translator.semantics.hit_objects`). Slang has
the type outside the ``dx`` namespace, and some of its functions in another form::

    HitObject::MakeMiss(index, ray)     dx::HitObject::MakeMiss(0, index, ray)
    a = h.GetAttributes<A>();           h.GetAttributes(a);
    h.GetRayDesc().TMax                 h.GetRayTCurrent()
    h.GetObjectToWorld()                h.GetObjectToWorld4x3()

Functions that HLSL has no counterpart of (hits made from separate operands, motion blur, OptiX) are refused.
"""

from __future__ import annotations

from .slang_object_nodes import ObjectProblem, nodes_below, reference
from .SlangAst import (
    AssignmentNode,
    ASTNode,
    FunctionCallNode,
    MemberAccessNode,
    MethodCallNode,
    VariableNode,
)

__all__ = ["import_hit_objects"]

_TYPE = "HitObject"
_FUNCTIONS = frozenset({"MakeNop", "MakeMiss", "TraceRay", "Invoke"})
_RAY_MEMBERS = {
    "Origin": "GetWorldRayOrigin",
    "TMin": "GetRayTMin",
    "Direction": "GetWorldRayDirection",
    "TMax": "GetRayTCurrent",
}
_TRANSFORMS = frozenset({"GetObjectToWorld", "GetWorldToObject"})
_ATTRIBUTES = "GetAttributes<"


def _is_ray_description(node):
    return (
        isinstance(node, MethodCallNode)
        and node.method == "GetRayDesc"
        and not node.args
    )


def _expression(node):
    """The CrossGL form of the read ``node`` of a ray description or a transform, or ``node``."""
    if isinstance(node, MemberAccessNode) and _is_ray_description(node.object):
        method = _RAY_MEMBERS.get(node.member)
        if method is not None:
            return MethodCallNode(node.object.object, method, [])
    if (
        isinstance(node, MethodCallNode)
        and node.method in _TRANSFORMS
        and not node.args
    ):
        return MethodCallNode(node.object, f"{node.method}4x3", [])
    return node


def _attribute_statements(node):
    """``a = h.GetAttributes<A>();`` as the statements that let the method write ``a``."""
    read = getattr(node, "right", None)
    if not (
        isinstance(node, AssignmentNode)
        and node.operator == "="
        and isinstance(read, MethodCallNode)
        and str(read.method).startswith(_ATTRIBUTES)
    ):
        return [node]
    place, declaration = node.left, []
    if isinstance(place, VariableNode) and place.vtype:
        place.qualifiers = [item for item in place.qualifiers or [] if item != "const"]
        declaration, place = [place], reference(place.name)
    return [*declaration, MethodCallNode(read.object, "GetAttributes", [place])]


def _static_call(node):
    if not isinstance(node.name, str) or not node.name.startswith(f"{_TYPE}::"):
        return
    function = node.name[len(_TYPE) + 2 :]
    if function not in _FUNCTIONS:
        raise ObjectProblem(f"{node.name}, which HLSL's hit objects do not have,")
    if function == "MakeMiss" and len(node.args) == 2:
        node.args.insert(0, "0")
    node.name = f"dx::{node.name}"


def import_hit_objects(ast) -> None:
    """Write the hit objects of ``ast`` as CrossGL's, in place."""
    parts = [
        value for value in vars(ast).values() if isinstance(value, (list, ASTNode))
    ]
    nodes = list(nodes_below(parts))
    if any(getattr(structure, "name", None) == _TYPE for structure in ast.structs):
        return
    if not any(
        getattr(node, field, None) == _TYPE
        for node in nodes
        for field in ("vtype", "return_type")
    ):
        return
    for node in nodes:
        for field in ("vtype", "return_type"):
            if getattr(node, field, None) == _TYPE:
                setattr(node, field, f"dx::{_TYPE}")
        if isinstance(node, FunctionCallNode):
            _static_call(node)
        for field, value in list(vars(node).items()):
            if isinstance(value, ASTNode):
                setattr(node, field, _expression(value))
            elif isinstance(value, list):
                value[:] = [
                    statement
                    for item in value
                    for statement in _attribute_statements(_expression(item))
                ]
    for node in nodes_below(parts):
        if _is_ray_description(node):
            raise ObjectProblem("HitObject.GetRayDesc() as a whole")
        if isinstance(node, MethodCallNode) and str(node.method).startswith(
            _ATTRIBUTES
        ):
            raise ObjectProblem(
                "HitObject.GetAttributes in the middle of an expression"
            )
