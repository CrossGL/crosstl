"""Import the hit objects of GL_EXT_shader_invocation_reorder as CrossGL's ``dx::HitObject``.

CrossGL spells hit objects as HLSL Shader Model 6.9 does (:mod:`crosstl.translator.semantics.hit_objects`). The GLSL
functions name the object as their first argument; HLSL returns it from static functions and reads it by methods::

    hitObjectRecordEmptyEXT(h);                  h = dx::HitObject::MakeNop();
    hitObjectTraceRayEXT(h, as, ..., payload);   h = dx::HitObject::TraceRay(as, ..., payload);
    hitObjectExecuteShaderEXT(h, payload);       dx::HitObject::Invoke(h, payload);
    hitObjectGetInstanceIdEXT(h)                 int(h.GetInstanceIndex())

``payload`` stays the location of a ``rayPayloadEXT`` variable and the ray four separate operands, as in CrossGL's form of
``traceRayEXT``; :mod:`crosstl.translator.semantics.hlsl_ray_interfaces` gives both their HLSL form. GLSL's integer
queries return ``int`` where HLSL's return ``uint``, and GLSL's instance *id* is HLSL's instance *index*.

GL_NV_shader_invocation_reorder has the same functions with the suffix ``NV``; its ``hitObjectRecordMissNV`` takes no ray
flags. A function with no counterpart here (motion blur, shader record addresses, triangle positions, ray queries) keeps its
name, which no generator declares, so it is refused.
"""

from __future__ import annotations

__all__ = [
    "HIT_OBJECT",
    "HIT_OBJECT_QUERIES",
    "REORDER_THREAD",
    "import_hit_object_call",
]

HIT_OBJECT = "dx::HitObject"
REORDER_THREAD = "dx::MaybeReorderThread"

# GLSL query -> (HLSL method, the CrossGL type that converts its result to the GLSL one, or None).
HIT_OBJECT_QUERIES = {
    "hitObjectIsEmptyEXT": ("IsNop", None),
    "hitObjectIsMissEXT": ("IsMiss", None),
    "hitObjectIsHitEXT": ("IsHit", None),
    "hitObjectGetRayTMinEXT": ("GetRayTMin", None),
    "hitObjectGetRayTMaxEXT": ("GetRayTCurrent", None),
    "hitObjectGetRayFlagsEXT": ("GetRayFlags", None),
    "hitObjectGetWorldRayOriginEXT": ("GetWorldRayOrigin", None),
    "hitObjectGetWorldRayDirectionEXT": ("GetWorldRayDirection", None),
    "hitObjectGetObjectRayOriginEXT": ("GetObjectRayOrigin", None),
    "hitObjectGetObjectRayDirectionEXT": ("GetObjectRayDirection", None),
    # CrossGL's mat4x3 is HLSL's float3x4: three rows of four numbers.
    "hitObjectGetObjectToWorldEXT": ("GetObjectToWorld3x4", "mat4x3"),
    "hitObjectGetWorldToObjectEXT": ("GetWorldToObject3x4", "mat4x3"),
    "hitObjectGetInstanceIdEXT": ("GetInstanceIndex", "int"),
    "hitObjectGetInstanceCustomIndexEXT": ("GetInstanceID", "int"),
    "hitObjectGetGeometryIndexEXT": ("GetGeometryIndex", "int"),
    "hitObjectGetPrimitiveIndexEXT": ("GetPrimitiveIndex", "int"),
    "hitObjectGetHitKindEXT": ("GetHitKind", None),
    "hitObjectGetShaderBindingTableRecordIndexEXT": ("GetShaderTableIndex", None),
}


def _trace(target, operands):
    return f"{target} = {HIT_OBJECT}::TraceRay({', '.join(operands)})"


def _invoke(target, payload):
    return f"{HIT_OBJECT}::Invoke({target}, {payload})"


def _reorder(target, hint):
    return f"{REORDER_THREAD}({', '.join([target, *hint])})"


def _statements(name, target, operands):
    """The CrossGL statements of the call ``name(target, *operands)``, or ``None`` when no overload fits."""
    count = len(operands)
    if name == "hitObjectRecordEmptyEXT" and count == 0:
        return [f"{target} = {HIT_OBJECT}::MakeNop()"]
    if name == "hitObjectRecordMissEXT" and count == 6:
        return [f"{target} = {HIT_OBJECT}::MakeMiss({', '.join(operands)})"]
    if name == "hitObjectTraceRayEXT" and count == 11:
        return [_trace(target, operands)]
    if name == "hitObjectExecuteShaderEXT" and count == 1:
        return [_invoke(target, operands[0])]
    if name == "hitObjectReorderExecuteEXT" and count in (1, 3):
        *hint, payload = operands
        return [_reorder(target, hint), _invoke(target, payload)]
    if name == "hitObjectTraceReorderExecuteEXT" and count in (11, 13):
        ray, hint, payload = operands[:10], operands[10:-1], operands[-1]
        return [
            _trace(target, [*ray, payload]),
            _reorder(target, hint),
            _invoke(target, payload),
        ]
    if name == "hitObjectSetShaderBindingTableRecordIndexEXT" and count == 1:
        return [f"{target}.SetShaderTableIndex({operands[0]})"]
    if name == "hitObjectGetAttributesEXT" and count == 1:
        return [f"{target}.GetAttributes({operands[0]})"]
    return None


def import_hit_object_call(codegen, name, args):
    """CrossGL for a GLSL hit object call, or ``None`` when ``name`` is not one that CrossGL has a form for."""
    name = str(name)
    if not name.startswith("hitObject") or not args:
        return None
    target, *operands = (codegen.generate_expression(arg) for arg in args)
    if name.endswith("NV"):
        name = f"{name[:-2]}EXT"
        if name == "hitObjectRecordMissEXT":
            operands.insert(0, "0")
    query = HIT_OBJECT_QUERIES.get(name)
    if query is not None and not operands:
        method, converted = query
        call = f"{target}.{method}()"
        return f"{converted}({call})" if converted else call
    statements = _statements(name, target, operands)
    # Each of these functions returns ``void``, so its call is a statement of its own.
    return None if statements is None else ";\n".join(statements)
