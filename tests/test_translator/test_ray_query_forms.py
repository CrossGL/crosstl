"""Ray queries passed to functions, and the reads whose name or form differs between the languages."""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl

GLSL = """#version 460
#extension GL_EXT_ray_query : require
layout(local_size_x = 1) in;
layout(set = 0, binding = 0) uniform accelerationStructureEXT tlas;
layout(set = 0, binding = 1) buffer B { float results[]; };
bool advance(rayQueryEXT q) { return rayQueryProceedEXT(q); }
void main() {
    rayQueryEXT q;
    rayQueryInitializeEXT(q, tlas, gl_RayFlagsNoneEXT, 0xff, vec3(0), 0.0, vec3(0, 0, 1), 10.0);
    while (advance(q)) { rayQueryConfirmIntersectionEXT(q); }
    mat4x3 m = rayQueryGetIntersectionObjectToWorldEXT(q, true);
    int i = rayQueryGetIntersectionPrimitiveIndexEXT(q, true);
    results[0] = m[3][0] + float(i);
}
"""
HLSL = """RaytracingAccelerationStructure tlas;
RWStructuredBuffer<float> results;
bool advance(inout RayQuery<RAY_FLAG_FORCE_OPAQUE> q) { return q.Proceed(); }
float finish(RayQuery<RAY_FLAG_FORCE_OPAQUE> q) { return q.CommittedRayT(); }
[numthreads(1, 1, 1)] void CSMain() {
    RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    RayDesc r;
    r.Origin = float3(0, 0, 0); r.TMin = 0; r.Direction = float3(0, 0, 1); r.TMax = 10;
    q.TraceRayInline(tlas, 0, 255, r);
    while (advance(q)) { q.CommitNonOpaqueTriangleHit(); }
    float4x3 n = q.CommittedWorldToObject4x3();
    results[0] = finish(q) + n[1][2];
}
"""
POSITIONS = """#version 460
#extension GL_EXT_ray_query : require
#extension GL_EXT_ray_tracing_position_fetch : require
layout(local_size_x = 1) in;
layout(set = 0, binding = 0) uniform accelerationStructureEXT tlas;
layout(set = 0, binding = 1) buffer B { float results[]; };
void main() {
    rayQueryEXT q;
    rayQueryInitializeEXT(q, tlas, gl_RayFlagsNoneEXT, 0xff, vec3(0), 0.0, vec3(0, 0, 1), 10.0);
    rayQueryProceedEXT(q);
    vec3 p[3];
    rayQueryGetIntersectionTriangleVertexPositionsEXT(q, true, p);
    results[0] = p[1].x;
}
"""


def _translate(tmp_path, source, target):
    path = tmp_path / ("probe.comp" if source.startswith("#version") else "probe.hlsl")
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


def _validated_spirv(tmp_path, source):
    code = _translate(tmp_path, source, "vulkan")
    if shutil.which("spirv-as") and shutil.which("spirv-val"):
        text, module = tmp_path / "probe.spvasm", tmp_path / "probe.spv"
        text.write_text(code, encoding="utf-8")
        for command in (
            ["spirv-as", str(text), "-o", str(module)],
            ["spirv-val", str(module)],
        ):
            checked = subprocess.run(
                command, capture_output=True, text=True, check=False
            )
            assert checked.returncode == 0, checked.stderr + code
    return code


@pytest.mark.parametrize("source", [GLSL, HLSL])
def test_spirv_uses_the_callers_query_in_a_function(tmp_path, source):
    code = _validated_spirv(tmp_path, source)
    assert "OpRayQueryProceedKHR" in code
    # One variable holds the query, and nothing loads it.
    query_type = re.search(r"(%\d+) = OpTypeRayQueryKHR", code).group(1)
    assert f"OpLoad {query_type} " not in code
    assert f"OpFunctionParameter {query_type}" not in code


def test_transposed_transform_read(tmp_path):
    assert "OpTranspose" in _validated_spirv(tmp_path, HLSL)
    glsl = _translate(tmp_path, HLSL, "opengl")
    assert "transpose(rayQueryGetIntersectionWorldToObjectEXT(q, true))" in glsl
    for target in ("directx", "slang"):
        assert "CommittedWorldToObject4x3()" in _translate(tmp_path, HLSL, target)


def test_glsl_parameter_has_no_qualifier(tmp_path):
    assert "bool advance(rayQueryEXT q)" in _translate(tmp_path, HLSL, "opengl")


def test_glsl_query_in_slang(tmp_path):
    code = _translate(tmp_path, GLSL, "slang")
    assert "bool advance(inout RayQuery<RAY_FLAG_NONE> q)" in code
    assert (
        "q.TraceRayInline(tlas, RAY_FLAG_NONE, 255, "
        "RayDesc(float3(0), 0.0, float3(0, 0, 1), 10.0));" in code
    )
    assert "float3x4 m = q.CommittedObjectToWorld3x4();" in code
    assert "int i = int(q.CommittedPrimitiveIndex());" in code


def test_glsl_transform_read_in_hlsl(tmp_path):
    assert "float3x4 m = q.CommittedObjectToWorld3x4();" in _translate(
        tmp_path, GLSL, "directx"
    )


def test_corners_of_the_hit_triangle(tmp_path):
    code = _validated_spirv(tmp_path, POSITIONS)
    assert "OpRayQueryGetIntersectionTriangleVertexPositionsKHR" in code
    slang = _translate(tmp_path, POSITIONS, "slang")
    assert "p = q.CommittedGetIntersectionTriangleVertexPositions();" in slang
    hlsl = _translate(tmp_path, POSITIONS, "directx")
    assert "p[1] = q.CommittedTriangleObjectPositions().p1;" in hlsl


def test_corners_stored_at_an_index_with_effects_are_refused_in_hlsl(tmp_path):
    source = POSITIONS.replace("(q, true, p);", "(q, true, all[k++]);")
    source = source.replace("vec3 p[3];", "vec3 p[3], all[2][3]; int k = 0;")
    with pytest.raises(ValueError, match="not as an array") as refused:
        _translate(tmp_path, source, "directx")
    assert refused.value.code == "project.translate.directx-ray-query-unsupported"
