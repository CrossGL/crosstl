"""The types of HLSL's ray values: the intrinsics of ray tracing shaders and the methods of a ``RayQuery``.

See the DirectX Raytracing specification, "Shader intrinsics" and "RayQuery intrinsics". Slang has both too. The
importers read the types to write out where HLSL cuts a vector, as in ``float2 p = WorldRayOrigin();``. The intrinsics
that return matrices are in :mod:`.hlsl_matrix_import`.
"""

from __future__ import annotations

from ...translator.ray_query_vocabulary import ray_query_result_type
from ..common_ast import FunctionCallNode, MemberAccessNode

__all__ = ["RAY_VALUES", "ray_query_value_type", "ray_value_raw_type"]

RAY_VALUES = {
    "DispatchRaysIndex": "uint3",
    "DispatchRaysDimensions": "uint3",
    "WorldRayOrigin": "float3",
    "WorldRayDirection": "float3",
    "ObjectRayOrigin": "float3",
    "ObjectRayDirection": "float3",
    "RayTMin": "float",
    "RayTCurrent": "float",
    "RayFlags": "uint",
    "HitKind": "uint",
    "InstanceIndex": "uint",
    "InstanceID": "uint",
    "PrimitiveIndex": "uint",
    "GeometryIndex": "uint",
}

# Matrices are missing: :mod:`.hlsl_matrix_import` types them.
_HLSL_NAMES = {
    "bool": "bool",
    "float": "float",
    "uint": "uint",
    "vec2": "float2",
    "vec3": "float3",
}


def ray_query_value_type(method):
    """The type that ``method`` of a ``RayQuery`` returns, or ``None`` for another name and for a matrix."""
    return _HLSL_NAMES.get(ray_query_result_type(method))


def ray_value_raw_type(importer, expr):
    """The HLSL type of ``expr`` when it calls one of these without arguments, otherwise ``None``."""
    if not isinstance(expr, FunctionCallNode) or expr.args:
        return None
    if isinstance(expr.name, str):
        name = importer.normalize_hlsl_intrinsic_name(expr.name)
        return None if name in importer.source_function_names else RAY_VALUES.get(name)
    if not isinstance(expr.name, MemberAccessNode):
        return None
    kind = ray_query_value_type(expr.name.member)
    if kind is None or importer.matrix_operand_is_array(expr.name.object):
        return None
    receiver = importer.struct_method_receiver_type(expr.name.object)
    return kind if importer.is_builtin_ray_query_type(receiver) else None
