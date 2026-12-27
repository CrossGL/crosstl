"""Entry points and calls of ray tracing stages in WGSL (see :mod:`..semantics.wgsl_ray_stages`)."""

from __future__ import annotations

from ..refusals import WGSLRefusal

__all__ = [
    "RAY_INPUT_IDENTIFIERS",
    "RAY_INPUT_TYPES",
    "RAY_SIGNED_IDENTIFIERS",
    "RAY_STAGE_BUILTINS",
    "generate_ray_tracing_operation",
]

_GENERATION = {"ray_invocation_id": "vec3<u32>", "num_ray_invocations": "vec3<u32>"}
_MISS = {
    **_GENERATION,
    "world_ray_origin": "vec3<f32>",
    "world_ray_direction": "vec3<f32>",
    "ray_t_min": "f32",
    "ray_t_current_max": "f32",
}
_HIT = {
    **_MISS,
    "instance_custom_data": "u32",
    "geometry_index": "u32",
    "object_ray_origin": "vec3<f32>",
    "object_ray_direction": "vec3<f32>",
    "object_to_world": "mat4x3<f32>",
    "world_to_object": "mat4x3<f32>",
    "hit_kind": "u32",
}
RAY_INPUT_TYPES = _HIT
RAY_STAGE_BUILTINS = {
    "ray_generation": frozenset(_GENERATION),
    "ray_miss": frozenset(_MISS),
    "ray_closest_hit": frozenset(_HIT) | {"instance_index", "primitive_index"},
    "ray_any_hit": frozenset(_HIT) | {"instance_index", "primitive_index"},
}
_NAMES = {
    "gl_LaunchID": "ray_invocation_id",
    "gl_LaunchSize": "num_ray_invocations",
    "gl_WorldRayOrigin": "world_ray_origin",
    "gl_WorldRayDirection": "world_ray_direction",
    "gl_ObjectRayOrigin": "object_ray_origin",
    "gl_ObjectRayDirection": "object_ray_direction",
    "gl_RayTmin": "ray_t_min",
    "gl_RayTmax": "ray_t_current_max",
    "gl_HitT": "ray_t_current_max",
    "gl_HitKind": "hit_kind",
    "gl_InstanceCustomIndex": "instance_custom_data",
    "gl_GeometryIndex": "geometry_index",
    "gl_ObjectToWorld": "object_to_world",
    "gl_WorldToObject": "world_to_object",
}
RAY_INPUT_IDENTIFIERS = {
    f"{name}{suffix}": builtin
    for name, builtin in _NAMES.items()
    for suffix in ("EXT", "NV")
}
RAY_SIGNED_IDENTIFIERS = frozenset(
    f"{name}{suffix}"
    for name in ("gl_InstanceCustomIndex", "gl_GeometryIndex")
    for suffix in ("EXT", "NV")
)


def generate_ray_tracing_operation(codegen, node):
    """The WGSL call of a trace; the pass has left no other ray tracing operation."""
    if node.operation != "TraceRay" or len(node.arguments) != 8:
        raise WGSLRefusal(
            f"WGSL target does not support the ray tracing operation {node.operation}"
        )
    scene, *ray, payload = map(codegen.generate_expression, node.arguments)
    return f"traceRay({scene}, RayDesc({', '.join(ray)}), &{payload})"
