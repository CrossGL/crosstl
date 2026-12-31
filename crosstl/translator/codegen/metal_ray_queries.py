"""Inline ray queries in Metal: ``RayQuery`` objects as ``intersection_query`` (Metal Shading Language 2.4).

CrossGL spells a ray query the DXR way (:mod:`..ray_query_vocabulary`). Metal traces it with
``intersection_query<triangle_data, instancing>``: ``reset`` starts the traversal, ``next`` advances it and stops at
each non-opaque triangle and each bounding box, and the candidate and committed hits are read through getters, as in
``DXR``'s ``TraceRayInline``, ``Proceed``, ``Candidate*`` and ``Committed*``.

Every operation is written as one small helper, so a query expression is evaluated once and the kinds of a hit have
the DXR values. Metal's ``instance_id`` is the position of the instance (``InstanceIndex``) and its
``user_instance_id`` the application's number (``InstanceID``). The transforms are ``float4x3``, the type CrossGL gives
``ObjectToWorld3x4()``; the ``4x3`` forms are their transposes.

Metal does not report the corners of a triangle. They are read from the primitive data that the host stores with the
geometry, where the data of each triangle starts with three ``packed_float3`` (:mod:`.metal_ray_pipeline`).

The ray flags of the query's type and of ``TraceRayInline`` are combined and applied to the ``intersection_params`` of
the trace (:mod:`.metal_ray_flags`). What Metal cannot report is refused: the hit group offset of an instance,
cluster numbers and the flags of a running query.
"""

from __future__ import annotations

from ..ray_query_vocabulary import ray_flag_value, ray_query_type_flags
from .metal_ray_flags import (
    constant_ray_flags,
    invalid_ray_flags_reason,
    metal_runtime_ray_flag_statements,
)

__all__ = ["METAL_RAY_QUERY_RETURN_TYPES", "MetalRayQueryMixin"]

_HIT_GETTERS = {
    "PrimitiveIndex": ("uint", "primitive_id"),
    "GeometryIndex": ("uint", "geometry_id"),
    "InstanceIndex": ("uint", "instance_id"),
    "InstanceID": ("uint", "user_instance_id"),
    "ObjectRayOrigin": ("vec3", "ray_origin"),
    "ObjectRayDirection": ("vec3", "ray_direction"),
    "TriangleBarycentrics": ("vec2", "triangle_barycentric_coord"),
    "ObjectToWorld": ("mat4x3", "object_to_world_transform"),
    "ObjectToWorld3x4": ("mat4x3", "object_to_world_transform"),
    "WorldToObject": ("mat4x3", "world_to_object_transform"),
    "WorldToObject3x4": ("mat4x3", "world_to_object_transform"),
}

# Operation: (CrossGL result type, Metal expression on ``query``).
_READS = {
    "Proceed": ("bool", "query.next()"),
    "WorldRayOrigin": ("vec3", "query.get_world_space_ray_origin()"),
    "WorldRayDirection": ("vec3", "query.get_world_space_ray_direction()"),
    "RayTMin": ("float", "query.get_ray_min_distance()"),
    "CandidateObjectRayTMin": ("float", "query.get_ray_min_distance()"),
    "CandidateTriangleRayT": ("float", "query.get_candidate_triangle_distance()"),
    "CommittedRayT": ("float", "query.get_committed_distance()"),
    "CandidateTriangleFrontFace": (
        "bool",
        "query.is_candidate_triangle_front_facing()",
    ),
    "CommittedTriangleFrontFace": (
        "bool",
        "query.is_committed_triangle_front_facing()",
    ),
    "CandidateProceduralPrimitiveNonOpaque": (
        "bool",
        "query.is_candidate_non_opaque_bounding_box()",
    ),
    "CandidateType": (
        "uint",
        "query.get_candidate_intersection_type() == "
        "metal::raytracing::intersection_type::bounding_box ? 1u : 0u",
    ),
}
for _hit in ("Candidate", "Committed"):
    for _name, (_type, _getter) in _HIT_GETTERS.items():
        _READS[f"{_hit}{_name}"] = (_type, f"query.get_{_hit.lower()}_{_getter}()")
    for _name in ("ObjectToWorld", "WorldToObject"):
        _getter = _HIT_GETTERS[_name][1]
        _READS[f"{_hit}{_name}4x3"] = (
            "mat3x4",
            f"transpose(query.get_{_hit.lower()}_{_getter}())",
        )

# Operation: (CrossGL result type, parameter, Metal expression on ``query`` and the parameter).
_INDEXED_READS = {
    f"{hit}TriangleVertexPosition": (
        "vec3",
        "uint index",
        f"float3(static_cast<const device packed_float3*>(query.get_{hit.lower()}_primitive_data())[index])",
    )
    for hit in ("Candidate", "Committed")
}

_COMMANDS = {
    "Abort": ("", "query.abort()"),
    "CommitNonOpaqueTriangleHit": ("", "query.commit_triangle_intersection()"),
    "CommitProceduralPrimitiveHit": (
        ", float distance",
        "query.commit_bounding_box_intersection(distance)",
    ),
}

_REFUSED = {
    "RayFlags": ("uint", "Metal does not report the flags of a query"),
    **{
        f"{hit}{name}": (result_type, reason)
        for hit in ("Candidate", "Committed")
        for name, result_type, reason in (
            (
                "InstanceContributionToHitGroupIndex",
                "uint",
                "Metal does not report the intersection function table offset of an instance",
            ),
            (
                "TriangleVertexPositions",
                "void",
                "the query does not report the positions of a triangle",
            ),
            (
                "TriangleObjectPosition",
                "void",
                "the query does not report the positions of a triangle",
            ),
            ("ClusterID", "uint", "Metal has no clusters"),
        )
    },
}
_REFUSED["ClusterID"] = ("uint", "Metal has no clusters")

METAL_RAY_QUERY_RETURN_TYPES = {
    "TraceRayInline": "void",
    "CommittedStatus": "uint",
    **{operation: result_type for operation, (result_type, _text) in _READS.items()},
    **{operation: read[0] for operation, read in _INDEXED_READS.items()},
    **{operation: "void" for operation in _COMMANDS},
    **{operation: result_type for operation, (result_type, _text) in _REFUSED.items()},
}

_COMMITTED_STATUS = """    switch (query.get_committed_intersection_type()) {
    case metal::raytracing::intersection_type::triangle:
        return 1u;
    case metal::raytracing::intersection_type::bounding_box:
        return 2u;
    default:
        return 0u;
    }
"""

_RAY_DESC = """struct CglRayDesc {
    float3 Origin;
    float TMin;
    float3 Direction;
    float TMax;

    CglRayDesc() {}

    CglRayDesc(float3 origin_value, float t_min_value, float3 direction_value, float t_max_value)
        : Origin(origin_value),
          TMin(t_min_value),
          Direction(direction_value),
          TMax(t_max_value) {}
};

"""


class MetalRayQueryMixin:
    """Ray query members of ``MetalCodeGen``."""

    def generate_metal_ray_query_call(self, operation, query_expr, arguments):
        operation = str(operation)
        arguments = list(arguments or [])
        self.require_metal_ray_query_runtime()
        if operation in _REFUSED:
            return self.refuse_metal_ray_query(operation, _REFUSED[operation][1])
        if operation == "TraceRayInline":
            return self.generate_metal_trace_ray_inline(query_expr, arguments)
        takes_one = (
            operation == "CommitProceduralPrimitiveHit" or operation in _INDEXED_READS
        )
        expected = 1 if takes_one else 0
        if len(arguments) != expected:
            return self.refuse_metal_ray_query(
                operation, f"it takes {expected} arguments, not {len(arguments)}"
            )
        self.required_metal_ray_query_helpers.add(operation)
        operands = [query_expr, *arguments]
        return (
            f"{self.metal_ray_query_helper_name(operation)}"
            f"({', '.join(self.generate_expression(operand) for operand in operands)})"
        )

    def generate_metal_trace_ray_inline(self, query_expr, arguments):
        """The trace helper call for ``(scene, flags, mask, ray)`` or the seven GLSL operands."""
        operation = "TraceRayInline"
        if len(arguments) not in {4, 7}:
            return self.refuse_metal_ray_query(
                operation,
                f"it takes a RayDesc or an origin, a minimum, a direction and a maximum, not {len(arguments)} "
                "arguments",
            )
        scene = self.metal_trace_ray_acceleration_structure_argument(
            arguments[0], self.generate_expression(arguments[0])
        )
        if scene["reason"] is not None:
            return self.refuse_metal_ray_query(operation, scene["reason"])
        if scene["type"] == "primitive_acceleration_structure":
            return self.refuse_metal_ray_query(
                operation, "the query traces an instance acceleration structure"
            )
        query_type = self.type_name_string(self.expression_result_type(query_expr))
        type_flags = ray_query_type_flags(query_type)
        if type_flags is None:
            return self.refuse_metal_ray_query(
                operation, f"the template flags of '{query_type}' are not ray flags"
            )
        type_value = ray_flag_value(type_flags)
        flags = self.generate_expression(arguments[1])
        constant = constant_ray_flags(arguments[1], self.literal_int_constants)
        if constant is not None:
            reason = invalid_ray_flags_reason(constant | type_value)
            if reason is not None:
                return self.refuse_metal_ray_query(operation, reason)
            flags = f"{constant | type_value}u"
        elif type_value:
            flags = f"uint({flags}) | {type_value}u"
        mask = self.generate_expression(arguments[2])
        if len(arguments) == 4:
            ray = self.generate_expression(arguments[3])
        else:
            operands = ", ".join(self.generate_expression(a) for a in arguments[3:])
            ray = f"CglRayDesc({operands})"
        self.required_metal_ray_desc_runtime = True
        self.required_metal_ray_query_helpers.add(operation)
        return (
            f"{self.metal_ray_query_helper_name(operation)}({self.generate_expression(query_expr)}, "
            f"{scene['argument']}, {flags}, {mask}, {ray})"
        )

    def refuse_metal_ray_query(self, operation, reason):
        return self.refuse_lowering(
            f"ray query: RayQuery.{operation} has no Metal intersection_query form: {reason}",
            self.metal_ray_query_default_value(METAL_RAY_QUERY_RETURN_TYPES[operation]),
        )

    def metal_ray_query_default_value(self, return_type):
        if return_type == "void":
            return ""
        return "false" if return_type == "bool" else f"{self.map_type(return_type)}(0)"

    def generate_metal_ray_query_helpers(self):
        code = _RAY_DESC if self.required_metal_ray_desc_runtime else ""
        if (
            self.required_metal_ray_query_runtime
            or self.required_metal_ray_query_helpers
        ):
            code += (
                "using CglRayQuery = metal::raytracing::intersection_query<"
                "metal::raytracing::triangle_data, metal::raytracing::instancing>;\n\n"
            )
        for operation in sorted(self.required_metal_ray_query_helpers):
            helper = self.metal_ray_query_helper_name(operation)
            query = "thread CglRayQuery& query"
            if operation == "TraceRayInline":
                setters = "".join(
                    f"    {statement};\n"
                    for statement in metal_runtime_ray_flag_statements(
                        "params", "ray_flags"
                    )
                )
                code += (
                    f"inline void {helper}({query}, instance_acceleration_structure scene, uint ray_flags, "
                    "uint instance_mask, CglRayDesc desc) {\n"
                    "    using namespace metal::raytracing;\n"
                    "    intersection_params params;\n"
                    f"{setters}"
                    "    query.reset(ray(desc.Origin, desc.Direction, desc.TMin, desc.TMax), scene, "
                    "instance_mask, params);\n"
                    "}\n\n"
                )
                continue
            if operation == "CommittedStatus":
                code += f"inline uint {helper}({query}) {{\n{_COMMITTED_STATUS}}}\n\n"
                continue
            if operation in _COMMANDS:
                parameters, statement = _COMMANDS[operation]
                code += f"inline void {helper}({query}{parameters}) {{\n    {statement};\n}}\n\n"
                continue
            if operation in _INDEXED_READS:
                result_type, parameter, expression = _INDEXED_READS[operation]
                query += f", {parameter}"
            else:
                result_type, expression = _READS[operation]
            code += (
                f"inline {self.map_type(result_type)} {helper}({query}) {{\n"
                f"    return {expression};\n}}\n\n"
            )
        return code
