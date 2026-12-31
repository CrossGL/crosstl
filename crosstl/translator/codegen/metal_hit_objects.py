"""Hit objects (shader execution reordering) in a ray tracing pipeline that is written for Metal.

HLSL Shader Model 6.9 and ``GL_EXT_shader_invocation_reorder`` split a trace in two: ``dx::HitObject::TraceRay`` finds the
hit and ``dx::HitObject::Invoke`` runs its closest-hit or miss shader (HLSL proposal 0027). In the pipelines of
:mod:`.metal_ray_pipeline` the kernel does both itself, so a hit object is an ordinary structure::

    dx::HitObject h;                      CrossGLHitObject h;
    h = dx::HitObject::MakeNop();         h = crossgl_empty_hit();
    h = dx::HitObject::TraceRay(...);     h = crossgl_trace_hit(crossgl_ray, ...);
    h.GetInstanceIndex()                  h.state.instance_index
    dx::HitObject::Invoke(h, payload);    crossgl_invoke_hit(h, payload);

``CrossGLHitObject`` holds the ray and its hit (``CrossGLRayState``), whether it encodes nothing, a miss or a hit, and
the index of its shader record. Metal has no way to reorder threads, and ``dx::MaybeReorderThread`` changes no result,
so :mod:`..semantics.shader_execution_reordering` leaves it out.
"""

from __future__ import annotations

import copy

from .. import ast as A
from ..semantics.hit_objects import HIT_OBJECT_TYPE, HitObjectUnsupportedError
from ..semantics.hub_types import call_name
from ..semantics.rewrite import is_pure

__all__ = ["HIT_OBJECT_STRUCT", "MetalHitObjects"]

HIT_OBJECT_STRUCT = "CrossGLHitObject"
_STATIC = f"{HIT_OBJECT_TYPE}::"
_KINDS = {"IsNop": 0, "IsMiss": 1, "IsHit": 2}
# Method -> the member of the hit's CrossGLRayState that holds its value.
_STATE_METHODS = {
    "GetRayTMin": "min_distance",
    "GetRayTCurrent": "distance",
    "GetRayFlags": "flags",
    "GetWorldRayOrigin": "origin",
    "GetWorldRayDirection": "direction",
    "GetObjectToWorld3x4": "object_to_world",
    "GetWorldToObject3x4": "world_to_object",
    "GetInstanceIndex": "instance_index",
    "GetInstanceID": "instance_id",
    "GetGeometryIndex": "geometry_index",
    "GetPrimitiveIndex": "primitive_index",
    "GetHitKind": "hit_kind",
}
_TRANSPOSED_METHODS = {
    "GetObjectToWorld4x3": "object_to_world",
    "GetWorldToObject4x3": "world_to_object",
}
_OBJECT_SPACE_METHODS = {
    "GetObjectRayOrigin": ("origin", 1.0),
    "GetObjectRayDirection": ("direction", 0.0),
}


def _call(name, *arguments):
    return A.FunctionCallNode(A.IdentifierNode(name), list(arguments))


def _uint(value):
    return A.LiteralNode(value, A.PrimitiveType("uint"))


class MetalHitObjects:
    """Writes the hit objects of one program for :class:`.metal_ray_pipeline._Lowering`."""

    def __init__(self, lowering, state):
        self.lowering = lowering
        self.state = state

    def refuse(self, detail):
        raise HitObjectUnsupportedError("metal", detail=detail)

    def use(self, *helpers):
        self.lowering.helpers.update({"hit_object", *helpers})

    def rename_types(self, program):
        for node in program.walk():
            if isinstance(node, A.NamedType) and node.name == HIT_OBJECT_TYPE:
                node.name = HIT_OBJECT_STRUCT
                self.use()

    def rewrite(self, node):
        """What Metal output has in place of ``node``, or ``None`` if it is no part of a hit object."""
        if not isinstance(node, A.FunctionCallNode):
            return None
        name = str(call_name(node))
        if name.startswith(_STATIC):
            return self.static_function(name[len(_STATIC) :], list(node.arguments))
        if isinstance(node.function, A.MemberAccessNode):
            return self.method(node.function, list(node.arguments))
        return None

    def static_function(self, function, arguments):
        if function == "MakeNop" and not arguments:
            self.use("empty_hit")
            return _call("crossgl_empty_hit")
        if function == "MakeMiss" and len(arguments) in (3, 6):
            self.use("make_miss")
            if len(arguments) == 6:
                arguments[2:] = [_call("CrossGLRay", *arguments[2:])]
            return _call("crossgl_make_miss", A.IdentifierNode(self.state), *arguments)
        if function == "TraceRay":
            self.use()
            return self.lowering.trace(arguments, "crossgl_trace_hit")
        if function == "Invoke" and len(arguments) == 2:
            self.use("invoke_hit")
            if isinstance(arguments[1], A.LiteralNode):
                self.lowering.refuse(
                    f"{HIT_OBJECT_TYPE}::Invoke names the payload location {arguments[1].value}, which no variable "
                    "declares"
                )
            return _call("crossgl_invoke_hit", *arguments)
        self.refuse(
            f"{HIT_OBJECT_TYPE}::{function} with {len(arguments)} operands has no counterpart"
        )
        return None

    def method(self, function, arguments):
        hit, name = function.object, function.member
        if not isinstance(name, str):
            return None

        def state(member):
            return A.MemberAccessNode(A.MemberAccessNode(hit, "state"), member)

        if not arguments:
            if name in _KINDS:
                kind = A.MemberAccessNode(hit, "kind")
                return A.BinaryOpNode(kind, "==", _uint(_KINDS[name]))
            if name in _STATE_METHODS:
                return state(_STATE_METHODS[name])
            if name in _TRANSPOSED_METHODS:
                return _call("transpose", state(_TRANSPOSED_METHODS[name]))
            if name in _OBJECT_SPACE_METHODS:
                if not is_pure(hit):
                    self.refuse(
                        f"{name}() of an object that an expression with effects chooses"
                    )
                member, last = _OBJECT_SPACE_METHODS[name]
                last = A.LiteralNode(last, A.PrimitiveType("float"))
                ray = _call("vec4", copy.deepcopy(state(member)), last)
                return A.BinaryOpNode(state("world_to_object"), "*", ray)
            if name == "GetShaderTableIndex":
                return A.MemberAccessNode(hit, "record")
        elif len(arguments) == 1:
            if name == "SetShaderTableIndex":
                self.use("set_hit_record")
                return _call("crossgl_set_hit_record", hit, arguments[0])
            if name.startswith("GetAttributes"):
                self.use("attributes", "read_attributes")
                return _call("crossgl_read_attributes", hit, arguments[0])
        return None
