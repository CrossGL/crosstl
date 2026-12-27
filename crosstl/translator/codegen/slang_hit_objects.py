"""Hit objects of HLSL Shader Model 6.9 in Slang's spelling, ``HitObject``.

CrossGL carries them as HLSL does (:mod:`..semantics.hit_objects`). Slang has the type and its functions without the
``dx`` namespace, for HLSL, SPIR-V and OptiX. Three of the methods exist in Slang for HLSL output only, so they are
written with ones that every target of Slang has::

    h.GetRayTCurrent()        h.GetRayDesc().TMax
    h.GetObjectToWorld3x4()   transpose(h.GetObjectToWorld())
    h.GetObjectToWorld4x3()   h.GetObjectToWorld()
"""

from __future__ import annotations

from .. import ast as A
from ..refusals import SlangRefusal
from ..semantics.hit_objects import HIT_OBJECT_TYPE
from ..semantics.hub_types import iter_functions
from ..semantics.rewrite import child_slot_list, get_child, set_child

__all__ = ["write_slang_hit_objects"]

_SLANG = "HitObject"
_TRANSFORMS = {
    f"Get{name}{shape}": (f"Get{name}", shape == "3x4")
    for name in ("ObjectToWorld", "WorldToObject")
    for shape in ("3x4", "4x3")
}


def write_slang_hit_objects(program) -> bool:
    """Give the hit objects of ``program`` Slang's names, in place; returns whether there were any."""
    found = False
    for node in list(program.walk()):
        if isinstance(node, A.NamedType) and node.name == HIT_OBJECT_TYPE:
            node.name = _SLANG
            found = True
        elif isinstance(node, A.IdentifierNode) and str(node.name).startswith(
            f"{HIT_OBJECT_TYPE}::"
        ):
            node.name = node.name[len("dx::") :]
            found = True
    if found:
        _rewrite(program)
        variables = _types(getattr(program, "global_variables", None))
        for function in iter_functions(program):
            declared = {**variables, **_types(function.parameters)}
            declared.update(_types(function.body.walk() if function.body else ()))
            _return_attributes(function, declared)
    return found


def _types(nodes):
    """The name of the type of each variable or parameter in ``nodes``."""
    found = {}
    for node in nodes or ():
        if isinstance(node, (A.VariableNode, A.ParameterNode)):
            declared = getattr(node, "var_type", None) or getattr(
                node, "param_type", None
            )
            found[node.name] = getattr(declared, "name", None)
    return found


def _return_attributes(function, declared):
    """Write ``h.GetAttributes(a);`` in ``function`` as an assignment."""
    for node in function.walk():
        if not isinstance(node, A.ExpressionStatementNode):
            continue
        call = node.expression
        method = getattr(call, "function", None)
        if (
            not isinstance(call, A.FunctionCallNode)
            or not isinstance(method, A.MemberAccessNode)
            or not str(method.member).startswith("GetAttributes")
            or len(call.arguments) != 1
        ):
            continue
        place = call.arguments[0]
        struct = declared.get(getattr(place, "name", None))
        if struct is None:
            raise SlangRefusal(
                "HitObject.GetAttributes into a place that is not a variable of a structure"
            )
        method.member = f"GetAttributes<{struct}>"
        call.arguments[:] = []
        node.expression = A.AssignmentNode(place, call)


def _rewrite(node):
    for field, key in child_slot_list(node):
        child = get_child(node, field, key)
        _rewrite(child)
        new = _portable(child)
        if new is not child:
            set_child(node, field, key, new)


def _portable(node):
    """The call ``node`` of a method that Slang has for HLSL only, by means of one it has for every target."""
    if not isinstance(node, A.FunctionCallNode) or node.arguments:
        return node
    method = node.function
    if not isinstance(method, A.MemberAccessNode):
        return node
    if method.member == "GetRayTCurrent":
        method.member = "GetRayDesc"
        return A.MemberAccessNode(node, "TMax")
    if method.member in _TRANSFORMS:
        method.member, transposed = _TRANSFORMS[method.member]
        if transposed:
            return A.FunctionCallNode(A.IdentifierNode("transpose"), [node])
    return node
