"""Residency queries and level clamps in Slang, and texel offsets on multisampled textures."""

import re
import shutil
import subprocess

import pytest

import crosstl

SPARSE = """#version 460
#extension GL_ARB_sparse_texture2 : require
#extension GL_ARB_sparse_texture_clamp : require
layout(binding = 0) uniform sampler2D s;
layout(binding = 1) uniform sampler2DArray a;
layout(binding = 2) uniform sampler3D v;
layout(binding = 3) uniform sampler2DShadow d;
layout(binding = 4) uniform samplerCube q;
layout(location = 0) in vec2 u;
layout(location = 0) out vec4 o;
void main() {
    vec4 c; float f; int r;
    %s
    o = c + f + float(sparseTexelsResidentARB(r));
}
"""
READS = [
    ("sparseTextureARB(s, u, c)", r"s\.Sample\(input\.u, int2\(0\), 0\.0, \w+\)"),
    (
        "sparseTextureLodOffsetARB(a, vec3(u, 1.0), 0.0, ivec2(1), c)",
        r"a\.SampleLevel\(float3\(input\.u, 1\.0\), 0\.0, int2\(1\), \w+\)",
    ),
    (
        "sparseTexelFetchARB(v, ivec3(1), 0, c)",
        r"v\.Load\(int4\(int3\(1\), 0\), int3\(0\), \w+\)",
    ),
    (
        "sparseTextureGradClampARB(s, u, u, u, 1.0, c)",
        r"s\.SampleGrad\(input\.u, input\.u, input\.u, int2\(0\), 1\.0, \w+\)",
    ),
    (
        "sparseTextureARB(d, vec3(u, 0.5), f)",
        r"d\.SampleCmp\(input\.u, 0\.5, int2\(0\), 0\.0, \w+\)",
    ),
]
HLSL = """
Texture2D<float4> t : register(t0);
Texture2D<float> d : register(t1);
Texture2DMS<float4> m : register(t2);
Texture2DMSArray<float4> layers : register(t3);
SamplerState s : register(s0);
SamplerComparisonState compare : register(s1);
float4 main(float2 u : TEXCOORD0) : SV_Target {
    float4 r = t.Sample(s, u, int2(1, 1), 1.0) + t.SampleGrad(s, u, u, u, int2(0, 0), 2.0);
    r += t.SampleBias(s, u, 0.5, int2(0, 1), 1.0) + d.SampleCmp(compare, u, 0.5, int2(1, 0), 1.0);
    r += m.Load(int2(u), 2, int2(1, -1)) + layers.Load(int3(u, 1), 2, int2(1, 1));
    return r;
}
"""


def _slang(tmp_path, source, extension):
    path = tmp_path / f"shader.{extension}"
    path.write_text(source)
    code = crosstl.translate(str(path), backend="slang", format_output=False)
    if shutil.which("slangc"):
        output = tmp_path / "out.slang"
        output.write_text(code)
        command = ["slangc", str(output), "-target", "spirv", "-o", "out.spv"]
        ran = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
        assert ran.returncode == 0, ran.stderr + code
        if shutil.which("spirv-val"):
            command = ["spirv-val", "--target-env", "vulkan1.2", "out.spv"]
            ran = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
            assert ran.returncode == 0, ran.stdout + ran.stderr + code
    return re.sub(r"\s+", " ", code)


@pytest.mark.parametrize(("read", "expected"), READS)
def test_a_sparse_read_takes_a_status(tmp_path, read, expected):
    code = _slang(tmp_path, SPARSE % f"r = {read};", "frag")
    assert re.search(expected, code), code
    assert re.search(r"CheckAccessFullyMapped\(uint\(r\)\)", code), code


@pytest.mark.parametrize(
    ("read", "reason"),
    [
        ("sparseTextureGatherARB(s, u, c)", "no overload with a status"),
        ("sparseTextureARB(q, vec3(u, 1.0), c)", "no offset dimension"),
    ],
)
def test_reads_without_a_status_in_slang_are_refused(tmp_path, read, reason):
    with pytest.raises(Exception, match=reason):
        _slang(tmp_path, SPARSE % f"r = {read};", "frag")


def test_clamped_samples_and_multisampled_offsets(tmp_path):
    code = _slang(tmp_path, HLSL, "hlsl")
    for expected in (
        r"t\.Sample\(s, u, int2\(1, 1\), 1\.0\)",
        r"t\.SampleGrad\(s, u, u, u, int2\(0, 0\), 2\.0\)",
        r"t\.SampleBias\(s, u, 0\.5, int2\(0, 1\), 1\.0, \w+\)",
        r"d\.SampleCmp\(compare, u, 0\.5, int2\(1, 0\), 1\.0, \w+\)",
        r"m\[[^;]*int2\(1, -1\)[^;]*, 2\]",
        r"layers\[[^;]*int3\(int2\(1, 1\), 0\)[^;]*, 2\]",
    ):
        assert re.search(expected, code), (expected, code)


@pytest.mark.parametrize("target", ["vulkan", "wgsl", "metal", "opengl"])
def test_a_multisampled_fetch_adds_its_offset(tmp_path, target):
    path = tmp_path / "shader.hlsl"
    path.write_text(
        "Texture2DMS<float4> m : register(t2);\n"
        "float4 main(float2 u : TEXCOORD0) : SV_Target { return m.Load(int2(u), 2, int2(1, -1)); }\n"
    )
    code = crosstl.translate(str(path), backend=target, format_output=False)
    expected = {
        "vulkan": r"= OpIAdd [\s\S]*= OpImageFetch %\d+ %\d+ %\d+ Sample %\d+\n",
        "wgsl": r"textureLoad\(m, .*vec2<i32>\(1, -1\).*, 2\)",
        "metal": r"m\.read\(.*int2\(1, -1\)",
        "opengl": r"texelFetch\(m, .*ivec2\(1, \(?-1\)",
    }[target]
    assert re.search(expected, code), code
