"""Texel buffers in WGSL output are storage buffers, and Metal's texture atomics reach every target."""

import re
import struct

import pytest

import crosstl
from crosstl.translator.refusals import WGSLRefusal
from tests.test_translator.test_memory_views import _results
from tools.coverage import validators

LANGUAGES = {"directx": "hlsl", "opengl": "glsl", "vulkan": "spirv"}
COUNTERS = """RWBuffer<uint> counts : register(u0);
RWBuffer<int> wide : register(u1);
Buffer<float> source : register(t2);
void step(RWBuffer<uint> list, uint i) {
    uint old;
    InterlockedCompareExchange(list[i], 5, 9, old);
    InterlockedExchange(list[i + 1], old, old);
    InterlockedMax(list[2], old);
}
[numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
    uint n, was;
    source.GetDimensions(n);
    step(counts, id.x);
    InterlockedAdd(counts[3], n, was);
    counts[4] = was;
    counts[5]++;
    --counts[6];
    wide[1] = int(source[1] + counts[7]);
}
"""
FORMATS = """#version 450
layout(local_size_x = 1) in;
layout(binding = 0, r32f) uniform imageBuffer one;
layout(binding = 1, rg32f) uniform imageBuffer two;
layout(binding = 2, rgba8) uniform imageBuffer packed;
layout(binding = 3, rgba16_snorm) uniform imageBuffer signs;
void main() {
    vec4 a = imageLoad(one, 0), b = imageLoad(two, 1);
    imageStore(one, 1, a + b);
    imageStore(two, 0, vec4(imageSize(two), a.w, 0.0, 0.0));
    imageStore(packed, 0, vec4(-2.0, 0.5, 3.0, 1.0));
    imageStore(signs, 0, vec4(-2.0, 0.5, 3.0, 1.0));
}
"""
METAL = """#include <metal_stdlib>
using namespace metal;
kernel void run(device uint* o [[buffer(0)]],
                texture_buffer<uint, access::read_write> c [[texture(0)]],
                uint i [[thread_position_in_grid]]) {
    uint4 r = c.atomic_fetch_add(i, uint4(3));
    c.atomic_fetch_sub(1u, 2);
    c.atomic_fetch_max(2u, uint4(8));
    c.atomic_store(uint4(6), 3u);
    c.fence();
    o[0] = r.x + c.atomic_exchange(4u, uint4(1)).x * 100;
    o[1] = c.atomic_load(2u).x;
    o[2] = c.get_width();
}
"""


def _bits(values):
    return [struct.unpack("<I", struct.pack("<f", value))[0] for value in values]


def _code(tmp_path, source, suffix, target):
    path = tmp_path / f"shader{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), target)


def _accepted(target, code):
    language = LANGUAGES.get(target, target)
    if validators.missing(language):
        return
    result = validators.validate(language, code, "compute")
    assert result.accepted, result.log + code


def test_hlsl_buffers_count_in_wgsl(tmp_path):
    counts = [5, 7, 1, 10, 0, 3, 3, 2]
    texels = _bits([9.0, 0, 0, 1, 4.0, 0, 0, 1])
    counts, wide, _source = _results(
        tmp_path, "wgsl", COUNTERS, ".hlsl", [counts, [0] * 8, texels]
    )
    assert counts == [9, 5, 7, 12, 10, 4, 2, 2]
    assert wide == [0, 0, 0, 0, 6, 0, 0, 1]


def test_glsl_formats_choose_the_elements(tmp_path):
    one, two, packed, signs = _results(
        tmp_path,
        "wgsl",
        FORMATS,
        ".comp",
        [_bits([1.5, 0.0]), _bits([0.0, 0.0, 2.0, 4.0]), [0] * 4, [0] * 4],
    )
    assert one == _bits([1.5, 3.5])
    assert two == _bits([2.0, 1.0, 2.0, 4.0])
    assert packed == _bits([0.0, 0.5, 1.0, 1.0])
    assert signs == _bits([-1.0, 0.5, 1.0, 1.0])


def test_metal_texture_atomics_have_their_values(tmp_path):
    out, texels = _results(
        tmp_path, "wgsl", METAL, ".metal", [[0] * 4, [4, 5, 6, 7, 2, 0]]
    )
    assert out == [204, 8, 6, 0]
    assert texels == [7, 3, 8, 6, 1, 0]


@pytest.mark.parametrize(
    "target", ["directx", "metal", "opengl", "slang", "vulkan", "wgsl"]
)
def test_texel_buffer_programs_are_valid(tmp_path, target):
    for source, suffix in ((COUNTERS, ".hlsl"), (FORMATS, ".comp"), (METAL, ".metal")):
        _accepted(target, _code(tmp_path, source, suffix, target))


@pytest.mark.parametrize("target", ["directx", "metal", "opengl", "slang", "vulkan"])
def test_atomics_on_metal_textures_are_valid(tmp_path, target):
    source = """#include <metal_stdlib>
using namespace metal;
uint4 bump(texture2d<uint, access::read_write> t, uint2 p) { return t.atomic_fetch_add(p, uint4(1)); }
kernel void run(texture2d<uint, access::read_write> c [[texture(1)]],
                texture2d_array<int, access::read_write> d [[texture(2)]],
                uint2 i [[thread_position_in_grid]]) {
    d.atomic_fetch_max(i, 2, int4(bump(c, i)));
    auto z = d.atomic_fetch_xor(i, 1, 5);
    c.atomic_store(uint4(z), i);
}
"""
    _accepted(target, _code(tmp_path, source, ".metal", target))


def test_a_parameter_with_two_kinds_of_elements_is_refused(tmp_path):
    source = """shader main {
    imageBuffer a @binding(0) @r32f;
    imageBuffer b @binding(1) @rgba8;
    vec4 at(imageBuffer t, int i) { return imageLoad(t, i); }
    compute { void main() { imageStore(a, 0, at(a, 1) + at(b, 1)); } }
}
"""
    with pytest.raises(WGSLRefusal, match="different formats"):
        _code(tmp_path, source, ".cgl", "wgsl")


@pytest.mark.parametrize("target", ["directx", "opengl", "slang", "vulkan"])
def test_increments_store_texels(tmp_path, target):
    source = """RWBuffer<uint> c; RWTexture2D<float2> t;
[numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
    c[6]++; --t[id.xy].y; for (uint i = 0; i < 3; i++) t[id.xy]--;
}
"""
    code = _code(tmp_path, source, ".hlsl", target)
    assert not re.search(r"\)(?:\.\w+)?(?:\+\+|--);", code)
    _accepted(target, code)


def test_a_glsl_helper_named_like_a_built_in_takes_an_image(tmp_path):
    source = """RWBuffer<uint> c;
void step(RWBuffer<uint> q, uint i) { InterlockedMax(q[i], 7); }
void mix(RWBuffer<uint> q, uint i) { step(q, i); step(q, i + 1); }
[numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) { mix(c, id.x); }
"""
    _accepted("opengl", _code(tmp_path, source, ".hlsl", "opengl"))
