"""The hit triangle's corners: a structure in HLSL, an array in SPIR-V, Slang and GLSL."""

import os
import shutil
import subprocess

import pytest

import crosstl
from tests.conformance.corpus import checks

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
GLSL_QUERY = """#version 460
#extension GL_EXT_ray_query : require
#extension GL_EXT_ray_tracing_position_fetch : require
layout(local_size_x = 1) in;
layout(binding = 0) uniform accelerationStructureEXT scene;
layout(binding = 1) buffer Result { vec4 results[]; };
void main() {
    rayQueryEXT q;
    rayQueryInitializeEXT(q, scene, gl_RayFlagsNoneEXT, 0xff, vec3(0), 0.0, vec3(0, 0, 1), 10.0);
    vec3 p[3];
    while (rayQueryProceedEXT(q)) {
        rayQueryGetIntersectionTriangleVertexPositionsEXT(q, false, p);
        results[1] = vec4(p[0] + p[2], 0.0);
    }
    rayQueryGetIntersectionTriangleVertexPositionsEXT(q, true, p);
    results[0] = vec4(cross(p[1] - p[0], p[2] - p[0]), 1.0);
}
"""
COMMANDS = {
    "vulkan": (
        "spirv-as --target-env ENV out -o out.spv && spirv-val --target-env ENV out.spv"
    ),
    "slang": "mv out out.slang && slangc out.slang -target spirv -o out.spv",
    "opengl": "glslangValidator --target-env vulkan1.2 -S STAGE out",
}


def _check_hlsl(tmp_path, code, stage):
    """Compile ``code`` with DXC's preview of Shader Model 6.10, where it is installed."""
    compiler = os.environ.get("CROSSTL_COVERAGE_DXC_PREVIEW") or shutil.which(
        "dxc-preview"
    )
    if not compiler:
        return
    (tmp_path / "out.hlsl").write_text(code)
    profile = (
        ["-T", "cs_6_10", "-E", "CSMain"] if stage == "comp" else ["-T", "lib_6_10"]
    )
    result = subprocess.run(
        [compiler, *profile, "out.hlsl", "-Fo", "out.dxil"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr + code


def _translate(tmp_path, source, target, stage, suffix=".hlsl"):
    path = tmp_path / f"corners{suffix}"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    if target == "metal":
        (tmp_path / "out.metal").write_text(code)
        verdict = checks.check(tmp_path / "out.metal", "metal", ["compute"])
        assert verdict["verdict"] in {"accepted", "unavailable"}, verdict.get("log")
        return code
    # Ray tracing stages are SPIR-V 1.4, and a ray query needs less.
    if target == "directx":
        _check_hlsl(tmp_path, code, stage)
        return code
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


def test_glsl_corners_reach_hlsl(tmp_path):
    code = _translate(tmp_path, GLSL_HIT, "directx", "rchit", ".rchit")
    assert "color.value = TriangleObjectPositions().p1;" in code


def test_a_computed_index_chooses_a_member_in_hlsl(tmp_path):
    body = """vec3 low = vec3(1e30);
    for (int i = 0; i < 3; ++i) { low = min(low, gl_HitTriangleVertexPositionsEXT[i]); }
    color = low;"""
    source = GLSL_HIT.replace("color = gl_HitTriangleVertexPositionsEXT[1];", body)
    code = " ".join(_translate(tmp_path, source, "directx", "rchit", ".rchit").split())
    assert (
        "((i == 0) ? TriangleObjectPositions().p0 : "
        "((i == 1) ? TriangleObjectPositions().p1 : TriangleObjectPositions().p2))"
        in code
    )


def test_a_ray_query_fills_an_array_in_hlsl(tmp_path):
    code = _translate(tmp_path, GLSL_QUERY, "directx", "comp", ".comp")
    for number in range(3):
        for state in ("Candidate", "Committed"):
            read = f"{state}TriangleObjectPositions().p{number};"
            assert f"p[{number}] = q.{read}" in code


def test_spirv_corners_reach_hlsl(tmp_path):
    code = _translate(tmp_path, GLSL_QUERY, "vulkan", "comp", ".comp")
    hlsl = _translate(tmp_path, code, "directx", "comp", ".spvasm")
    assert hlsl.count("TriangleObjectPositions()") == 6


WHOLE = """vec3 first(vec3 p[3]) { return p[0]; }
vec3 corner(int i) { return gl_HitTriangleVertexPositionsEXT[i]; }
void main() {
    vec3 p[3] = gl_HitTriangleVertexPositionsEXT;
    color = first(gl_HitTriangleVertexPositionsEXT) + corner(2) + p[1];
}
"""


def test_the_array_as_an_argument_is_a_copy_in_hlsl(tmp_path):
    source = GLSL_HIT[: GLSL_HIT.index("void main()")] + WHOLE
    code = _translate(tmp_path, source, "directx", "rchit", ".rchit")
    for number in range(3):
        read = f"[{number}] = TriangleObjectPositions().p{number};"
        assert f"crossgl_triangle_corners{read}" in code and f" p{read}" in code
    assert "first(crossgl_triangle_corners)" in code


def test_a_metal_hit_shader_reads_the_primitive_data(tmp_path):
    source = GLSL_HIT[: GLSL_HIT.index("void main()")] + WHOLE
    code = _translate(tmp_path, source, "metal", "rchit", ".rchit")
    assert "const device packed_float3* vertex_positions;" in code
    assert "return float3(crossgl_ray.vertex_positions[i]);" in code
    assert "first(crossgl_triangle_corners)" in code
    assert "gl_HitTriangle" not in code


def test_a_metal_any_hit_shader_takes_the_primitive_data(tmp_path):
    body = "if (gl_HitTriangleVertexPositionsEXT[1].x > 0.5) { ignoreIntersectionEXT; }"
    source = GLSL_HIT.replace("color = gl_HitTriangleVertexPositionsEXT[1];", body)
    parameter = (
        "const device packed_float3* crossgl_vertex_positions [[primitive_data]]"
    )
    code = _translate(tmp_path, source, "metal", "rahit", ".rahit")
    assert parameter in code
    assert "crossgl_incoming.vertex_positions = crossgl_vertex_positions;" in code
    source = GLSL_HIT.replace("gl_HitTriangleVertexPositionsEXT[1]", "vec3(0.0)")
    assert "[[primitive_data]]" not in _translate(
        tmp_path, source, "metal", "rahit", ".rahit"
    )


@pytest.mark.parametrize("source, suffix", [(HIT, "rchit"), (QUERY, "comp")])
def test_hlsl_corners_reach_metal(tmp_path, source, suffix):
    code = _translate(tmp_path, source, "metal", suffix)
    assert "TriangleObjectPositions" not in code
    if suffix == "comp":
        assert "query.get_committed_primitive_data())[index]" in code
        assert "query.get_candidate_primitive_data())[index]" in code
    else:
        assert "float3(crossgl_ray.vertex_positions[2])" in code


def test_a_ray_query_fills_an_array_in_metal(tmp_path):
    code = _translate(tmp_path, GLSL_QUERY, "metal", "comp", ".comp")
    for number in range(3):
        for state in ("candidate", "committed"):
            read = f"cgl_ray_query_{state}_triangle_vertex_position(q, {number});"
            assert f"p[{number}] = {read}" in code
