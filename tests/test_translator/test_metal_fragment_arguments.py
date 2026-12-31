"""Buffers, textures and names of several Metal fragment functions in one file."""

import re

import pytest

from tests.graphics_compile_helpers import GRAPHICS_TARGETS, compiled

HEADER = """
#include <metal_stdlib>
using namespace metal;
struct Input { float4 position [[position]]; float2 uv; };
"""
# Three functions of one file read buffer 1: as a vector, and as structures whose layouts differ.
SHARED_BUFFER_INDEX = HEADER + """
struct Curve { float points[3]; uint count; };
struct Window { uint2 size; uint time; float weight; };
fragment float4 flat_color(Input in [[stage_in]], constant float4& color [[buffer(1)]]) { return color; }
fragment float4 curved(Input in [[stage_in]], constant Curve& curve [[buffer(1)]]) {
    return curve.points[1] * curve.count;
}
fragment float4 windowed(Input in [[stage_in]], constant Window& window [[buffer(1)]]) {
    return window.size.x + window.weight;
}
"""
# A number has the name of a texture that another function reads.
TEXTURE_NAME_TWICE = HEADER + """
struct Reader {
    depth2d<float> shadow;
    texture2d<float> tex;
    sampler smp;
    float2 place;
    uint raw() { return shadow.read(ushort2(place)) * 0x1p32f; }
    float4 color(float2 uv) {
        ushort depth = raw();
        return tex.sample(smp, uv) + shadow.sample(smp, uv) + float(depth >> 8);
    }
};
fragment float4 paint(Input in [[stage_in]], texture2d<float> tex [[texture(0)]],
                      depth2d<float> depth [[texture(1)]], sampler smp [[sampler(0)]]) {
    Reader reader;
    reader.shadow = depth;
    reader.tex = tex;
    reader.smp = smp;
    reader.place = in.position.xy;
    return reader.color(in.uv);
}
"""
PROGRAMS = {
    "shared buffer index": SHARED_BUFFER_INDEX,
    "texture name twice": TEXTURE_NAME_TWICE,
}


@pytest.mark.parametrize("target", GRAPHICS_TARGETS)
@pytest.mark.parametrize("name", PROGRAMS)
def test_fragment_arguments(tmp_path, target, name):
    assert compiled(tmp_path, PROGRAMS[name], target)


# HLSL's generated entry points are VSMain, PSMain and CSMain.
NAMED_LIKE_ENTRIES = {
    "structure": (
        """
struct PSMain { float4 color; float4 twice() { return color * 2; } };
fragment float4 paint(Input in [[stage_in]]) { PSMain main_; main_.color = in.uv.xyxy; return main_.twice(); }
"""
    ),
    "constant": (
        """
constant float PSMain = 0.5;
fragment float4 paint(Input in [[stage_in]]) { return in.uv.xyxy * PSMain; }
"""
    ),
    "function": (
        """
float4 PSMain(float2 uv) { return uv.xyxy * 3; }
fragment float4 paint(Input in [[stage_in]]) { return PSMain(in.uv); }
"""
    ),
}


@pytest.mark.parametrize("target", ["directx", "slang"])
@pytest.mark.parametrize("kind", NAMED_LIKE_ENTRIES)
def test_names_of_generated_entry_points(tmp_path, target, kind):
    (code,) = compiled(tmp_path, HEADER + NAMED_LIKE_ENTRIES[kind], target)
    if target == "directx":
        assert re.search(r"float4 PSMain_2\(", code), code
