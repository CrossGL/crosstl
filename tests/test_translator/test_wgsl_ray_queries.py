"""Ray queries in WGSL output (naga's ``wgpu_ray_query``) and in SPIR-V input."""

import re

import pytest

import crosstl
from crosstl.translator.semantics.wgsl_ray_queries import WGSLRayQueryUnsupportedError
from tests.test_translator.test_wgsl_resource_arrays import _wgsl

GLSL = """#version 460
#extension GL_EXT_ray_query : require
layout(local_size_x = 1) in;
layout(binding = 0) uniform accelerationStructureEXT scene;
layout(binding = 1) buffer Out { vec4 o[]; };
void main()
{
    rayQueryEXT q;
    rayQueryInitializeEXT(q, scene, gl_RayFlagsTerminateOnFirstHitEXT, 0xFF, vec3(0), 0.1, vec3(0, 0, 1), 100.0);
    while (rayQueryProceedEXT(q)) {
        if (rayQueryGetIntersectionTypeEXT(q, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
            rayQueryConfirmIntersectionEXT(q);
        } else {
            rayQueryGenerateIntersectionEXT(q, 1.0);
        }
    }
    if (rayQueryGetIntersectionTypeEXT(q, true) == gl_RayQueryCommittedIntersectionTriangleEXT) {
        o[0] = vec4(rayQueryGetIntersectionTEXT(q, true), rayQueryGetIntersectionBarycentricsEXT(q, true), 1);
        o[1].xyz = rayQueryGetIntersectionObjectRayDirectionEXT(q, true);
        o[2].xyz = rayQueryGetIntersectionObjectToWorldEXT(q, true) * vec4(1);
        o[3] = vec4(rayQueryGetIntersectionInstanceCustomIndexEXT(q, true), rayQueryGetRayTMinEXT(q), 0, 0);
    }
    rayQueryTerminateEXT(q);
}
"""
HLSL = """
RaytracingAccelerationStructure scene;
RWStructuredBuffer<float4> outp;
{helper}
[numthreads(1, 1, 1)]
void main()
{{
    RayDesc ray;
    ray.Origin = 0; ray.Direction = float3(0, 0, 1); ray.TMin = 0; ray.TMax = 100;
    RayQuery<RAY_FLAG_CULL_NON_OPAQUE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    q.Proceed();
    {body}
}}
"""
METAL = """
#include <metal_stdlib>
using namespace metal;
using namespace raytracing;
kernel void trace(instance_acceleration_structure scene [[buffer(0)]], device float* outp [[buffer(1)]])
{
    intersection_query<triangle_data, instancing> q;
    ray r(float3(0), float3(0, 0, 1), 0.0, 100.0);
    intersection_params p;
    q.reset(r, scene, 0xff, p);
    while (q.next()) { q.commit_triangle_intersection(); }
    if (q.get_committed_intersection_type() == intersection_type::triangle) outp[0] = q.get_committed_distance();
}
"""
SPIRV = """
               OpCapability Shader
               OpCapability RayQueryKHR
               OpExtension "SPV_KHR_ray_query"
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main"
               OpExecutionMode %main LocalSize 1 1 1
               OpName %q "q"
               OpName %scene "scene"
               OpName %Out "Out"
               OpName %outp "outp"
               OpDecorate %scene DescriptorSet 0
               OpDecorate %scene Binding 0
               OpDecorate %array ArrayStride 4
               OpDecorate %Out BufferBlock
               OpMemberDecorate %Out 0 Offset 0
               OpDecorate %outp DescriptorSet 0
               OpDecorate %outp Binding 1
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
      %query = OpTypeRayQueryKHR
  %query_ptr = OpTypePointer Private %query
          %q = OpVariable %query_ptr Private
     %struct = OpTypeAccelerationStructureKHR
 %struct_ptr = OpTypePointer UniformConstant %struct
      %scene = OpVariable %struct_ptr UniformConstant
       %uint = OpTypeInt 32 0
        %int = OpTypeInt 32 1
       %bool = OpTypeBool
      %float = OpTypeFloat 32
         %v3 = OpTypeVector %float 3
      %array = OpTypeRuntimeArray %float
        %Out = OpTypeStruct %array
    %Out_ptr = OpTypePointer Uniform %Out
       %outp = OpVariable %Out_ptr Uniform
  %float_ptr = OpTypePointer Uniform %float
     %uint_4 = OpConstant %uint 4
   %uint_255 = OpConstant %uint 255
      %int_0 = OpConstant %int 0
      %int_1 = OpConstant %int 1
    %float_0 = OpConstant %float 0
  %float_100 = OpConstant %float 100
     %origin = OpConstantComposite %v3 %float_0 %float_0 %float_0
       %main = OpFunction %void None %fn
      %entry = OpLabel
     %loaded = OpLoad %struct %scene
               OpRayQueryInitializeKHR %q %loaded %uint_4 %uint_255 %origin %float_0 %origin %float_100
       %more = OpRayQueryProceedKHR %bool %q
               OpRayQueryConfirmIntersectionKHR %q
          %t = OpRayQueryGetIntersectionTKHR %float %q %int_1
     %custom = OpRayQueryGetIntersectionInstanceCustomIndexKHR %int %q %int_1
     %number = OpConvertSToF %float %custom
        %sum = OpFAdd %float %t %number
      %place = OpAccessChain %float_ptr %outp %int_0 %int_0
               OpStore %place %sum
               OpReturn
               OpFunctionEnd
"""


def test_glsl_ray_query_keeps_the_ray_that_naga_does_not_report(tmp_path):
    code = _wgsl(tmp_path, GLSL, ".comp")
    assert code.index("enable wgpu_ray_query;") < code.index("struct")
    assert "rayQueryInitialize(&q, scene, RayDesc(q_flags," in code
    assert ".world_to_object * vec4<f32>(q_ray.Direction, 0.0)" in code
    assert "q_ray.TMin" in code
    assert "rayQueryTerminate(&q);" in code


def test_the_flags_of_the_type_of_a_query_are_part_of_its_trace(tmp_path):
    body = "if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) outp[0] = q.CommittedRayT();"
    code = _wgsl(tmp_path, HLSL.format(helper="", body=body), ".hlsl")
    assert re.search(r"q_flags = \(.* \| 128u\);", code)
    assert "rayQueryGetCommittedIntersection(&q).kind == 1u" in code


def test_transposed_transforms(tmp_path):
    body = "outp[0] = mul(float4(1, 2, 3, 1), q.CommittedObjectToWorld4x3()).x;"
    code = _wgsl(tmp_path, HLSL.format(helper="", body=body), ".hlsl")
    assert "transpose(rayQueryGetCommittedIntersection(&q).object_to_world)" in code


def test_an_entry_point_may_take_the_acceleration_structure(tmp_path):
    code = _wgsl(tmp_path, METAL, ".metal")
    assert "var scene: acceleration_structure;" in code


@pytest.mark.parametrize(
    ("helper", "body", "reason"),
    [
        (
            "float hit(inout RayQuery<RAY_FLAG_CULL_NON_OPAQUE> r) { return r.CommittedRayT(); }",
            "outp[0] = hit(q);",
            "local variable",
        ),
        (
            "",
            "outp[0] = q.CandidateProceduralPrimitiveNonOpaque();",
            "does not report",
        ),
    ],
)
def test_what_naga_cannot_express_is_refused(tmp_path, helper, body, reason):
    source = HLSL.format(helper=helper, body=body)
    with pytest.raises(WGSLRayQueryUnsupportedError, match=reason):
        _wgsl(tmp_path, source, ".hlsl")


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("cgl", "q.CommitNonOpaqueTriangleHit();"),
        ("directx", "q.CommittedRayT()"),
        ("opengl", "rayQueryConfirmIntersectionEXT(q);"),
        ("slang", "q.CommitNonOpaqueTriangleHit();"),
        ("vulkan", "OpRayQueryConfirmIntersectionKHR"),
        ("metal", "commit_triangle_intersection"),
    ],
)
def test_spirv_ray_queries_are_read_as_queries(tmp_path, target, expected):
    path = tmp_path / "query.spvasm"
    path.write_text(SPIRV, encoding="utf-8")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert expected in code


def test_spirv_ray_queries_reach_wgsl(tmp_path):
    code = _wgsl(tmp_path, SPIRV, ".spvasm")
    # A private query of the entry point is a local variable, which is all that naga takes.
    assert code.index("fn compute_main") < code.index("var q: ray_query;")
    assert re.search(r"i32\(rayQueryGetCommittedIntersection\(&q\)", code)


def test_a_hit_is_committed_at_a_distance_from_a_buffer(tmp_path):
    source = """#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;
kernel void k(instance_acceleration_structure scene [[buffer(0)]], device float* t [[buffer(1)]],
              device float* o [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  ray r; r.origin = float3(0, 0, -1); r.direction = float3(0, 0, 1); r.min_distance = 0; r.max_distance = 100;
  intersection_query<triangle_data, instancing> q; intersection_params p; q.reset(r, scene, p);
  while (q.next()) {
    if (q.get_candidate_intersection_type() == intersection_type::bounding_box) q.commit_bounding_box_intersection(t[i]);
    else q.commit_triangle_intersection();
  }
  o[i] = q.get_committed_distance();
}
"""
    # naga does not evaluate an operand of rayQueryGenerateIntersection that reads memory.
    code = _wgsl(tmp_path, source, ".metal")
    assert re.search(
        r"let (\w+): f32 = t\[i\];\s*{ let (\w+) = \1; rayQueryGenerateIntersection\(&q, \2\); }",
        code,
    )
