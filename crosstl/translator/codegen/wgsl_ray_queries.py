"""Ray queries in WGSL output, with naga's extension ``wgpu_ray_query``.

:mod:`..semantics.wgsl_ray_queries` leaves the operations that naga has. A hit is read from the ``RayIntersection`` of
the query. Its ``kind`` has the values of DXR's ``COMMITTED_STATUS`` for a committed hit; a candidate bounding box is
``RAY_QUERY_INTERSECTION_AABB``, which is DXR's candidate type 1.
"""

from __future__ import annotations

from ..ray_query_vocabulary import ray_query_result_type
from ..refusals import WGSLRefusal

__all__ = [
    "RAY_QUERY_ENABLE_DIRECTIVE",
    "RAY_TYPE_NAMES",
    "generate_ray_query_operation",
    "ray_query_operation_type",
    "ray_query_type_name",
]

RAY_QUERY_ENABLE_DIRECTIVE = "enable wgpu_ray_query;"
RAY_TYPE_NAMES = {
    "accelerationStructureEXT": "acceleration_structure",
    "accelerationStructure": "acceleration_structure",
    "RaytracingAccelerationStructure": "acceleration_structure",
    "RayQuery": "ray_query",
    "rayQuery": "ray_query",
    "rayQueryEXT": "ray_query",
}
_COMMANDS = {
    "Proceed": "rayQueryProceed(&{0})",
    "Abort": "rayQueryTerminate(&{0})",
    "CommitNonOpaqueTriangleHit": "rayQueryConfirmIntersection(&{0})",
    # naga refuses a distance that the call itself loads from a variable.
    "CommitProceduralPrimitiveHit": (
        "{{ let hit_t = {1}; rayQueryGenerateIntersection(&{0}, hit_t); }}"
    ),
}
_MEMBERS = {
    "InstanceID": "instance_custom_data",
    "InstanceIndex": "instance_index",
    "PrimitiveIndex": "primitive_index",
    "GeometryIndex": "geometry_index",
    "InstanceContributionToHitGroupIndex": "sbt_record_offset",
    "TriangleBarycentrics": "barycentrics",
    "TriangleFrontFace": "front_face",
    "TriangleRayT": "t",
    "RayT": "t",
    "ObjectToWorld": "object_to_world",
    "ObjectToWorld3x4": "object_to_world",
    "WorldToObject": "world_to_object",
    "WorldToObject3x4": "world_to_object",
}


def ray_query_type_name(name):
    """The WGSL type of a ray query or an acceleration structure named ``name``, or ``None``."""
    return RAY_TYPE_NAMES.get(str(name).split("<")[0])


def ray_query_operation_type(node):
    """The CrossGL type of the value that the operation ``node`` gives, or ``None``."""
    return ray_query_result_type(node.operation)


def generate_ray_query_operation(codegen, node):
    """The WGSL expression of the ray query operation ``node``."""
    query = codegen.generate_expression(node.query_expr)
    operation = str(node.operation)
    arguments = [
        codegen.generate_expression(argument) for argument in node.arguments or []
    ]
    if operation == "Start" and len(arguments) == 7:
        scene, *ray = arguments
        return f"rayQueryInitialize(&{query}, {scene}, RayDesc({', '.join(ray)}))"
    if operation in _COMMANDS:
        if len(arguments) != (operation == "CommitProceduralPrimitiveHit"):
            raise WGSLRefusal(
                f"WGSL target cannot lower {operation}() with {len(arguments)} arguments"
            )
        return _COMMANDS[operation].format(query, *arguments)
    if operation == "CommittedStatus":
        return f"rayQueryGetCommittedIntersection(&{query}).kind"
    if operation == "CandidateType":
        kind = f"rayQueryGetCandidateIntersection(&{query}).kind"
        return f"select(0u, 1u, {kind} == RAY_QUERY_INTERSECTION_AABB)"
    for hit in ("Candidate", "Committed"):
        member = _MEMBERS.get(operation[len(hit) :])
        if operation.startswith(hit) and member is not None:
            return f"rayQueryGet{hit}Intersection(&{query}).{member}"
    raise WGSLRefusal(f"WGSL target cannot lower the ray query operation {operation}()")
