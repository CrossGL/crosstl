"""HLSL output that samples textures of integers, which Direct3D does from Shader Model 6.7."""

import pytest

import crosstl
from crosstl.project.directx_toolchain import (
    dxc_profile_for_source,
    minimum_shader_model,
)
from tests.graphics_compile_helpers import compiled

METAL = """
#include <metal_stdlib>
using namespace metal;
struct Varying { float4 position [[position]]; float2 uv; };
uint4 helper(texture2d<uint> source, sampler nearest, float2 uv) { return source.sample(nearest, uv); }
fragment uint4 pick(Varying in [[stage_in]], texture2d<uint> image [[texture(0)]],
                    texturecube<uint> sides [[texture(1)]], texture2d_array<uint> layers [[texture(2)]],
                    sampler nearest [[sampler(0)]], constant float& mip [[buffer(0)]]) {
    return helper(image, nearest, in.uv) + sides.sample(nearest, float3(in.uv, 1.0), level(mip))
        + layers.sample(nearest, in.uv, 2);
}
"""
READS = """
#include <metal_stdlib>
using namespace metal;
struct Varying { float4 position [[position]]; float2 uv; };
fragment float4 pick(Varying in [[stage_in]], texture2d<uint> image [[texture(0)]],
                     texture2d<float> colors [[texture(1)]], sampler smooth [[sampler(0)]]) {
    return colors.sample(smooth, in.uv) + float4(image.read(uint2(in.position.xy)));
}
"""
GLSL = """#version 460
layout(binding = 0) uniform usampler2D image;
layout(location = 0) in vec2 uv;
layout(location = 0) out uvec4 color;
void main() { color = texture(image, uv); }
"""


def _hlsl(tmp_path, source, suffix):
    path = tmp_path / f"shader{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="directx", format_output=False)


@pytest.mark.parametrize("source, suffix", [(METAL, ".metal"), (GLSL, ".frag")])
def test_sampled_integers_need_shader_model_6_7(tmp_path, source, suffix):
    code = _hlsl(tmp_path, source, suffix)
    assert minimum_shader_model(code) == (6, 7)
    assert dxc_profile_for_source("ps_6_0", code) == "ps_6_7"
    assert dxc_profile_for_source("ps_6_8", code) == "ps_6_8"


def test_texels_that_are_read_need_no_newer_model(tmp_path):
    assert minimum_shader_model(_hlsl(tmp_path, READS, ".metal")) is None


@pytest.mark.parametrize("source", [METAL, READS])
def test_dxc_compiles_both(tmp_path, source):
    assert compiled(tmp_path, source, "directx")
