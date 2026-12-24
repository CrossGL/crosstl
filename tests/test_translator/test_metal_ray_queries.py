"""Inline ray queries in Metal output trace with ``intersection_query``."""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.metal_ray_queries import METAL_RAY_QUERY_RETURN_TYPES

HLSL = """
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float4> results : register(u0);
cbuffer Trace : register(b0) {{ uint traceFlags; }};
{helpers}
[numthreads(1, 1, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{{
    RayDesc ray;
    ray.Origin = float3(0, 0, 0);
    ray.Direction = float3(0, 0, 1);
    ray.TMin = 0.01;
    ray.TMax = 1000.0;
    {body}
}}
"""

TRACE = "RayQuery<RAY_FLAG_NONE> q; q.TraceRayInline(scene, RAY_FLAG_NONE, 0xFF, ray); q.Proceed(); "


def translate(source, tmp_path, name="query.hlsl"):
    path = tmp_path / name
    path.write_text(source)
    output = crosstl.translate(str(path), "metal", format_output=False)
    xcrun = shutil.which("xcrun")
    if xcrun is not None:
        metal = tmp_path / "query.metal"
        metal.write_text(output)
        subprocess.run(
            [xcrun, "-sdk", "macosx", "metal", "-std=metal3.0", "-c", str(metal)]
            + ["-o", str(tmp_path / "query.air")],
            check=True,
        )
    return output


def hlsl(body, tmp_path, helpers=""):
    return translate(HLSL.format(body=body, helpers=helpers), tmp_path)


def test_traversal_loop(tmp_path):
    output = hlsl(
        """
        RayQuery<RAY_FLAG_NONE> q;
        q.TraceRayInline(scene, RAY_FLAG_NONE, 0xFF, ray);
        while (q.Proceed()) {
            if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
                if (q.CandidateTriangleFrontFace()) q.CommitNonOpaqueTriangleHit();
            } else if (q.CandidateProceduralPrimitiveNonOpaque()) {
                q.CommitProceduralPrimitiveHit(0.5);
            } else {
                q.Abort();
            }
        }
        if (q.CommittedStatus() == COMMITTED_PROCEDURAL_PRIMITIVE_HIT) results[0] = q.CommittedRayT();
        """,
        tmp_path,
    )
    assert (
        "query.reset(ray(desc.Origin, desc.Direction, desc.TMin, desc.TMax), scene, instance_mask, params);"
        in output
    )
    for statement in (
        "return query.next();",
        "query.commit_triangle_intersection();",
        "query.commit_bounding_box_intersection(distance);",
        "query.abort();",
        "ray.TMin = 0.01;",
        "while (cgl_ray_query_proceed(q)) {",
        "if (cgl_ray_query_candidate_type(q) == 0u) {",
        "if (cgl_ray_query_committed_status(q) == 2u) {",
    ):
        assert statement in output


@pytest.mark.parametrize(
    ("query_flags", "call_flags", "expected"),
    [
        ("RAY_FLAG_NONE", "RAY_FLAG_NONE", "0u"),
        ("RAY_FLAG_FORCE_OPAQUE", "RAY_FLAG_NONE", "1u"),
        (
            "RAY_FLAG_CULL_OPAQUE | RAY_FLAG_SKIP_TRIANGLES",
            "RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH",
            "324u",
        ),
        ("RAY_FLAG_NONE", "traceFlags", "trace.traceFlags"),
        ("RAY_FLAG_CULL_NON_OPAQUE", "traceFlags", "uint(trace.traceFlags) | 128u"),
    ],
)
def test_flags_of_the_type_and_the_call_combine(
    query_flags, call_flags, expected, tmp_path
):
    output = hlsl(
        f"RayQuery<{query_flags}> q; q.TraceRayInline(scene, {call_flags}, 0xFF, ray); q.Proceed();"
        " results[0] = q.CommittedRayT();",
        tmp_path,
    )
    assert f"cgl_ray_query_trace_ray_inline(q, scene, {expected}, 255, ray);" in output


@pytest.mark.parametrize(
    ("expression", "getter"),
    [
        ("float4(q.CommittedPrimitiveIndex(), 0, 0, 0)", "get_committed_primitive_id"),
        ("float4(q.CandidateGeometryIndex(), 0, 0, 0)", "get_candidate_geometry_id"),
        # InstanceIndex is the position of the instance, InstanceID the application's number.
        ("float4(q.CommittedInstanceIndex(), 0, 0, 0)", "get_committed_instance_id"),
        ("float4(q.CommittedInstanceID(), 0, 0, 0)", "get_committed_user_instance_id"),
        (
            "float4(q.CandidateTriangleRayT(), 0, 0, 0)",
            "get_candidate_triangle_distance",
        ),
        ("float4(q.RayTMin(), 0, 0, 0)", "get_ray_min_distance"),
        (
            "float4(q.CommittedTriangleBarycentrics(), 0, 0)",
            "get_committed_triangle_barycentric_coord",
        ),
        ("float4(q.WorldRayOrigin(), 0)", "get_world_space_ray_origin"),
        ("float4(q.WorldRayDirection(), 0)", "get_world_space_ray_direction"),
        ("float4(q.CandidateObjectRayOrigin(), 0)", "get_candidate_ray_origin"),
        ("float4(q.CommittedObjectRayDirection(), 0)", "get_committed_ray_direction"),
    ],
)
def test_hit_getters(expression, getter, tmp_path):
    output = hlsl(f"{TRACE} results[0] = {expression};", tmp_path)
    assert f"return query.{getter}();" in output


def test_transforms_keep_their_shape(tmp_path):
    output = hlsl(
        TRACE + "results[0] = float4(mul(q.CommittedObjectToWorld3x4(), ray_point), 0);"
        " float4x3 rows = q.CandidateWorldToObject4x3(); results[1] = float4(rows[3], 0);",
        tmp_path,
        "static const float4 ray_point = float4(1, 2, 3, 1);",
    )
    assert (
        "inline float4x3 cgl_ray_query_committed_object_to_world3x4(thread CglRayQuery& query) {\n"
        "    return query.get_committed_object_to_world_transform();" in output
    )
    assert (
        "inline float3x4 cgl_ray_query_candidate_world_to_object4x3(thread CglRayQuery& query) {\n"
        "    return transpose(query.get_candidate_world_to_object_transform());"
        in output
    )


def test_queries_in_arrays_and_reference_parameters(tmp_path):
    output = hlsl(
        "RayQuery<RAY_FLAG_NONE> q[2]; q[1].TraceRayInline(scene, RAY_FLAG_NONE, 1, ray);"
        " results[0] = nearest(q[1]);",
        tmp_path,
        "float nearest(inout RayQuery<RAY_FLAG_NONE> q) { q.Proceed(); return q.CommittedRayT(); }",
    )
    assert "CglRayQuery q[2];" in output
    assert "float nearest(thread CglRayQuery& q)" in output


def test_glsl_ray_query(tmp_path):
    output = translate(
        """#version 460
#extension GL_EXT_ray_query : require
layout(local_size_x = 1) in;
layout(binding = 0) uniform accelerationStructureEXT scene;
layout(std430, binding = 1) buffer Results { vec4 values[]; };
void main() {
    rayQueryEXT q;
    rayQueryInitializeEXT(q, scene, gl_RayFlagsCullBackFacingTrianglesEXT, 0xFF,
                          vec3(0.0), 0.01, vec3(0.0, 0.0, 1.0), 1000.0);
    rayQueryProceedEXT(q);
    if (rayQueryGetIntersectionTypeEXT(q, true) == gl_RayQueryCommittedIntersectionTriangleEXT)
        values[0] = vec4(rayQueryGetIntersectionObjectToWorldEXT(q, true) * vec4(1.0), 0.0);
}
""",
        tmp_path,
        "query.comp",
    )
    assert (
        in output
        "scene, 16u, 255, CglRayDesc(float3(0.0), 0.01, float3(0.0, 0.0, 1.0), 1000.0));"
        in output
    )
    assert "if (cgl_ray_query_committed_status(q) == 1u) {" in output


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        (
            TRACE
            + "results[0] = q.CommittedInstanceContributionToHitGroupIndex();",
            "does not report the intersection function table offset",
        ),
        (TRACE + "results[0] = q.RayFlags();", "does not report the flags"),
        (
            "RayQuery<RAY_FLAG_FORCE_OPAQUE> q;"
            " q.TraceRayInline(scene, RAY_FLAG_CULL_OPAQUE, 0xFF, ray);",
            "combine more than one of FORCE_OPAQUE",
        ),
    ],
)
def test_what_metal_cannot_report_is_refused(body, reason, tmp_path):
    with pytest.raises(ValueError, match=reason):
        hlsl(body, tmp_path)


def test_every_operation_has_a_result_type():
    for hit in ("Candidate", "Committed"):
        for name in ("PrimitiveIndex", "InstanceID", "ObjectToWorld4x3", "ClusterID"):
            assert f"{hit}{name}" in METAL_RAY_QUERY_RETURN_TYPES
