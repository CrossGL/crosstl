"""Texel offsets that are scalars or on multisample textures, which HLSL alone has, and offsets beside a level."""

import re

import pytest

import crosstl
from tools.coverage import validators

SCALAR = """
Texture2D t : register(t0); Texture3D v : register(t1); Texture2DArray a : register(t2); SamplerState s : register(s0);
float4 main(float3 uv : TEXCOORD0) : SV_Target {
    const int one = 1;
    return t.SampleLevel(s, uv.xy, 0.0, 0) + t.Sample(s, uv.xy, one) + v.Sample(s, uv, -2) + a.Sample(s, uv, 3)
        + t.SampleGrad(s, uv.xy, uv.xx, uv.yy, 1) + t.SampleBias(s, uv.xy, 0.5, 1);
}
"""
MULTISAMPLE = """
Texture2DMS<float4> m : register(t0); Texture2DMSArray<float4> a : register(t1);
float4 main(float4 p : SV_Position) : SV_Target {
    int2 o = int2(p.xy) & 1;
    return m.Load(int2(p.xy), 1, int2(0, 0)) + m.Load(int2(p.xy), 1, o) + a.Load(int3(p.xy, 1), 1, int2(1, -1));
}
"""
VALIDATORS = {"opengl": "glsl", "directx": "hlsl", "vulkan": "spirv"}


def translate(tmp_path, source, backend):
    path = tmp_path / "shader.hlsl"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def accepted(generated, target):
    target = VALIDATORS.get(target, target)
    if validators.available(target):
        verdict = validators.validate(target, generated, "fragment")
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize(
    ("target", "offsets"),
    [
        ("opengl", ["ivec2(0)", "ivec2(1)", "ivec3((-2))", "ivec2(3)"]),
        ("webgl", ["ivec2(0)", "ivec2(1)", "ivec3((-2))", "ivec2(3)"]),
        ("metal", ["int2(0)", "int2(1)", "int3(-2)", "int2(3)"]),
        ("slang", ["int2(0)", "int2(1)", "int3(-2)", "int2(3)"]),
        ("vulkan", []),
        ("wgsl", ["vec2<i32>(0", "vec2<i32>(1", "vec3<i32>(", "vec2<i32>(3"]),
        ("directx", []),
    ],
)
def test_a_scalar_offset_becomes_a_vector(tmp_path, target, offsets):
    generated = translate(tmp_path, SCALAR, target)
    for offset in offsets:
        assert offset in generated
    accepted(generated, target)


@pytest.mark.parametrize("sampler", ["sampler s [[sampler(0)]]", ""])
@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl", "slang"])
def test_the_level_of_a_comparison_is_no_offset(tmp_path, target, sampler):
    """``comparison_sampler``, as Metal's samplers are read for depth textures, is an argument of its own."""
    path = tmp_path / "shader.metal"
    parameter = f", {sampler}" if sampler else ""
    local = "" if sampler else "constexpr sampler s(compare_func::less);"
    path.write_text(f"""#include <metal_stdlib>
using namespace metal;
fragment float4 shadow(float4 p [[position]], float2 uv [[user(uv)]], depth2d<float> d [[texture(0)]],
                       depth2d_array<float> layers [[texture(1)]]{parameter}) {{
  {local}
  float near = d.sample_compare(s, uv, 0.5f, level(0), int2(1, -1));
  return float4(near, layers.sample_compare(s, uv, 1, 0.5f, level(0), int2(2, 3)), 0, 1);
}}
""")
    generated = crosstl.translate(str(path), backend=target, format_output=False)
    vector = {"opengl": "ivec2(", "wgsl": "vec2<i32>("}.get(target, "int2(")
    if target != "vulkan":
        assert f"{vector}2, 3)" in generated
    accepted(generated, target)


@pytest.mark.parametrize("target", ["opengl", "gles", "metal", "slang", "vulkan"])
def test_a_multisample_fetch_moves_its_position(tmp_path, target):
    generated = translate(tmp_path, MULTISAMPLE, target)
    assert "texelFetchOffset" not in generated
    if target == "opengl":
        assert re.search(r"texelFetch\(m, ivec2\(gl_FragCoord\.xy\), 1\)", generated)
        assert "+ ivec3(ivec2(1, (-1)), 0)" in generated
    if target != "gles":
        accepted(generated, target)


def test_a_ray_query_needs_no_ray_tracing_extension(tmp_path):
    path = tmp_path / "shader.frag"
    path.write_text(
        "#version 460\n#extension GL_EXT_ray_tracing : enable\n#extension GL_EXT_ray_query : enable\n"
        "layout(binding = 0) uniform accelerationStructureEXT scene;\nlayout(location = 0) out vec4 c;\n"
        "void main() { rayQueryEXT q; rayQueryInitializeEXT(q, scene, gl_RayFlagsTerminateOnFirstHitEXT, 255,\n"
        "vec3(0), 0.01, vec3(1), 10.0); rayQueryProceedEXT(q); c = vec4(1); }\n"
    )
    generated = crosstl.translate(str(path), backend="opengl", format_output=False)
    assert "GL_EXT_ray_tracing" not in generated
    assert "#extension GL_EXT_ray_query" in generated
    accepted(generated, "opengl")
