"""HLSL's structure of the hit triangle's corners as the arrays of SPIR-V, Slang and GLSL."""

import shutil
import subprocess

import pytest

import crosstl

HIT = """struct [raypayload] Payload { float4 color : read(caller) : write(anyhit, closesthit); };
RWStructuredBuffer<float3> outp : register(u0);
[shader("closesthit")]
void main(inout Payload payload, in BuiltInTriangleIntersectionAttributes attributes) {
    outp[0] = TriangleObjectPositions().p0 + TriangleObjectPositions().p2;
}
"""
QUERY = """RWStructuredBuffer<float3> outp : register(u1);
RaytracingAccelerationStructure scene : register(t0);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    RayQuery<RAY_FLAG_FORCE_OPAQUE> query;
    RayDesc ray;
    ray.Origin = float3(0, 0, 0); ray.Direction = float3(0, 0, 1); ray.TMin = 0; ray.TMax = 10;
    query.TraceRayInline(scene, 0, 0xff, ray);
    while (query.Proceed()) { outp[1] = query.CandidateTriangleObjectPositions().p1; }
    outp[0] = query.CommittedTriangleObjectPositions().p0;
}
"""
GLSL_HIT = """#version 460
#extension GL_EXT_ray_tracing : require
#extension GL_EXT_ray_tracing_position_fetch : require
layout(location = 0) rayPayloadInEXT vec3 color;
void main() { color = gl_HitTriangleVertexPositionsEXT[1]; }
"""
COMMANDS = {
    "vulkan": (
        "spirv-as --target-env ENV out -o out.spv && spirv-val --target-env ENV out.spv"
    ),
    "slang": "mv out out.slang && slangc out.slang -target spirv -o out.spv",
    "opengl": "glslangValidator --target-env vulkan1.2 -S STAGE out",
}


def _translate(tmp_path, source, target, stage, suffix=".hlsl"):
    path = tmp_path / f"corners{suffix}"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    # Ray tracing stages are SPIR-V 1.4, and a ray query needs less.
    environment = "vulkan1.1" if stage == "comp" else "vulkan1.2"
    command = COMMANDS[target].replace("STAGE", stage).replace("ENV", environment)
    tool = {"vulkan": "spirv-val", "slang": "slangc", "opengl": "glslangValidator"}
    if shutil.which(tool[target]):
        (tmp_path / "out").write_text(code)
        result = subprocess.run(
            ["sh", "-c", command], cwd=tmp_path, capture_output=True, text=True
        )
        assert result.returncode == 0, result.stdout + result.stderr + code
    return code


@pytest.mark.parametrize(
    "target, read",
    [
        ("vulkan", "BuiltIn HitTriangleVertexPositionsKHR"),
        ("slang", "HitTriangleVertexPosition(0) + HitTriangleVertexPosition(2)"),
        ("opengl", "gl_HitTriangleVertexPositionsEXT[2]"),
    ],
)
def test_a_hit_shader_reads_the_corners(tmp_path, target, read):
    assert read in _translate(tmp_path, HIT, target, "rchit")


@pytest.mark.parametrize(
    "target, read",
    [
        ("vulkan", "OpRayQueryGetIntersectionTriangleVertexPositionsKHR"),
        ("slang", "query.CommittedGetIntersectionTriangleVertexPositions()[0]"),
    ],
)
def test_a_ray_query_reads_the_corners(tmp_path, target, read):
    assert read in _translate(tmp_path, QUERY, target, "comp")


def test_glsl_corners_reach_spirv(tmp_path):
    code = _translate(tmp_path, GLSL_HIT, "vulkan", "rchit", ".rchit")
    assert "OpCapability RayTracingPositionFetchKHR" in code
