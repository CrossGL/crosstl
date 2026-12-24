"""Object and world matrices of ray queries, in each target's spelling."""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.semantics.ray_queries import RayQueryUnsupportedError

GLSL = """#version 460
#extension GL_EXT_ray_query : require
#extension GL_EXT_ray_tracing_position_fetch : require
layout(local_size_x = 1) in;
layout(binding = 0) uniform accelerationStructureEXT scene;
layout(std430, binding = 1) buffer Values { vec4 values[]; };
void main() {
    rayQueryEXT q;
    rayQueryInitializeEXT(q, scene, gl_RayFlagsNoneEXT, 0xFFu, vec3(0), 0.0, vec3(0, 0, 1), 9.0);
    rayQueryProceedEXT(q);
    BODY
}
"""
GLSL_MATRICES = GLSL.replace(
    "BODY",
    """mat4x3 m = rayQueryGetIntersectionObjectToWorldEXT(q, true);
    values[0].xyz = m * vec4(values[1].xyz, 1);
    values[2].xyz = rayQueryGetIntersectionWorldToObjectEXT(q, false) * vec4(1);
    values[3].xyz = rayQueryGetIntersectionWorldToObjectEXT(q, true)[3];""",
)
HLSL = """
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float4> values : register(u0);
[numthreads(1, 1, 1)]
void main() {
    RayQuery<RAY_FLAG_NONE> q;
    RayDesc ray;
    ray.Origin = 0;
    ray.TMin = 0;
    ray.Direction = float3(0, 0, 1);
    ray.TMax = 9;
    q.TraceRayInline(scene, 0, 255, ray);
    q.Proceed();
    float4x3 m = q.CommittedObjectToWorld4x3();
    values[0].xyz = mul(float4(1, 2, 3, 1), m);
    values[1].xyz = mul(float4(1, 2, 3, 1), q.CandidateWorldToObject4x3());
    values[2].xyz = mul(q.CandidateWorldToObject3x4(), float4(1, 2, 3, 1));
}
"""
SOURCES = {"comp": GLSL_MATRICES, "hlsl": HLSL}


def _translate(tmp_path, suffix, source, backend):
    path = tmp_path / f"shader.{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def test_glsl_matrices_get_the_hlsl_names(tmp_path):
    text = _translate(tmp_path, "comp", GLSL_MATRICES, "directx")
    assert "float3x4 m = q.CommittedObjectToWorld3x4();" in text
    assert "mul(q.CandidateWorldToObject3x4(), float4(1, 1, 1, 1))" in text
    assert "(q.CommittedWorldToObject3x4())._m03_m13_m23" in text


def test_hlsl_keeps_both_orientations(tmp_path):
    text = _translate(tmp_path, "hlsl", HLSL, "directx")
    assert "float4x3 m = q.CommittedObjectToWorld4x3();" in text
    assert "mul(float4(1, 2, 3, 1), q.CandidateWorldToObject4x3())" in text
    assert "mul(q.CandidateWorldToObject3x4(), float4(1, 2, 3, 1))" in text


def test_a_4x3_matrix_is_the_transpose_in_glsl_and_spirv(tmp_path):
    text = _translate(tmp_path, "hlsl", HLSL, "opengl")
    assert (
        "mat3x4 m = transpose(rayQueryGetIntersectionObjectToWorldEXT(q, true));"
        in text
    )
    assert "ray.Origin = vec3(0);" in text
    text = _translate(tmp_path, "hlsl", HLSL, "vulkan")
    assert text.count("OpTranspose") == 2


def test_directx_refuses_the_vertex_positions_of_a_hit(tmp_path):
    source = GLSL.replace(
        "BODY",
        "vec3 p[3]; rayQueryGetIntersectionTriangleVertexPositionsEXT(q, true, p); values[0].xyz = p[1];",
    )
    with pytest.raises(
        RayQueryUnsupportedError, match="CommittedTriangleVertexPositions"
    ):
        _translate(tmp_path, "comp", source, "directx")


@pytest.mark.parametrize("suffix", SOURCES)
@pytest.mark.parametrize("backend", ["directx", "opengl", "vulkan"])
def test_output_compiles(tmp_path, suffix, backend):
    text = _translate(tmp_path, suffix, SOURCES[suffix], backend)
    binary = str(tmp_path / "out.spv")
    tool, options, name = {
        "directx": ("dxc", ["-T", "cs_6_6", "-E", "CSMain"], "out.hlsl"),
        "opengl": (
            "glslangValidator",
            ["--target-env", "vulkan1.2", "-V", "-o", binary],
            "out.comp",
        ),
        "vulkan": ("spirv-as", ["-o", binary], "out.spvasm"),
    }[backend]
    if shutil.which(tool) is None:
        pytest.skip(f"{tool} is not installed")
    output = tmp_path / name
    output.write_text(text)
    result = subprocess.run(
        [tool, *options, str(output)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr + text
