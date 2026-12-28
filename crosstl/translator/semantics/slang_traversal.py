"""Slang's OptiX multilevel traversal queries (hlsl.meta.slang).

The handle is an opaque 64-bit value. There is no portable equivalent of these
functions on the other ray tracing targets.
"""

TRAVERSAL_KIND = "TRAVERSABLE_TRANSFORM_TYPE"

# Name to (argument count, Slang result type).
TRAVERSAL_QUERIES = {
    "GetInstanceTraversable": (2, "uint64_t"),
    "GetTraversableChild": (1, "uint64_t"),
    "GetTraversableInstanceId": (1, "uint"),
    "GetTraversableObjectToWorld": (1, "float3x4"),
    "GetTraversableWorldToObject": (1, "float3x4"),
    "GetTraversableTransformType": (1, TRAVERSAL_KIND),
    "GetTransformListHandle": (1, "uint64_t"),
    "GetTransformListSize": (0, "uint"),
}
