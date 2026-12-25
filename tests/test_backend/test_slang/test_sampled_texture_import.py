"""Slang's sampled textures and typed buffers: texel types, subscripts, clamps and residency."""

import re

import pytest

import crosstl

TEXTURES = """
Texture2D<float> single;
Texture2D<uint2> pairs;
Texture2D<vector<uint, 3>> triples;
Texture2DArray<int> layers;
Texture2D<uint> many[4];
Texture1D<float4> line;
Texture2DMS<float2> samples;
Sampler2D<int4> combined;
SamplerState s;
uint2 fetch(Texture2D<uint2> t, int2 p) { return t.Load(int3(p, 0)) + t[p]; }
[shader("fragment")]
float4 main(float2 u : U, nointerpolation int3 w : W) : SV_Target {
    int2 p = int2(u);
    float a = single.Sample(s, u) + single.Load(int3(u, 0));
    uint2 b = fetch(pairs, p);
    uint3 c = triples.Load(w);
    int d = layers.Load(int4(w, 0)) + layers[w];
    uint e = many[1][p + 1] + many[2].Load(int3(p, 0));
    float4 f = line[w.x] + line.Load(int2(1, 0));
    float2 g = samples.Load(p, 1) + samples[p, 2];
    int4 h = combined.Load(int3(p, 1));
    return f + float4(a + g.x, b.x + c.z, d + h.y, e) + single.Gather(s, u);
}
"""
BUFFERS = """
Buffer<uint2> pairs;
Buffer<float4> colours;
RWBuffer<float> result;
RWBuffer<uint> counters;
[shader("compute")] [numthreads(1, 1, 1)]
void main(uint3 i : SV_DispatchThreadID) {
    uint n, old;
    pairs.GetDimensions(n);
    result[i.x] = pairs[i.x].y + pairs.Load(3).x + n + result[3];
    result[4] += colours.Load(1).y;
    InterlockedAdd(counters[2], 3, old);
    result.GetDimensions(n);
    counters[1] = old + n;
}
"""
SPARSE = """
Texture2D<float4> t;
Texture2D<float2> two;
Texture2D<float> depth;
Texture2DMS<float4> samples;
SamplerState s;
SamplerComparisonState compare;
[shader("fragment")]
float4 main(float2 u : U) : SV_Target {
    uint status;
    float4 r = t.Sample(s, u, int2(0), 0.5, status);
    if (!CheckAccessFullyMapped(status)) r = 0;
    r.xy += two.SampleLevel(s, u, 1.0, int2(1), status);
    r += t.Sample(s, u, int2(1), 0.5) + t.SampleBias(s, u, 0.25, int2(1), 0.5, status);
    r += depth.SampleCmp(compare, u, 0.5, int2(1), 0.5, status);
    return r + samples.Load(int2(u), 1, int2(1)) + status;
}
"""


def _translate(tmp_path, source, target):
    path = tmp_path / "shader.slang"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


def test_textures_keep_their_texel_type(tmp_path):
    code = _translate(tmp_path, TEXTURES, "cgl")
    for declaration in (
        "texture2D single;",
        "utexture2D pairs;",
        "utexture2D triples;",
        "itexture2DArray layers;",
        "utexture2D many[4];",
        "isampler2D combined;",
        "uvec2 fetch(utexture2D t, ivec2 p)",
    ):
        assert declaration in code, declaration
    for read in (
        "texture(single, s, u).x + texelFetch(single, ivec2(u), 0).x",
        "texelFetch(t, p, 0).xy + texelFetch(t, p, 0).xy",
        "texelFetch(triples, w.xy, w.z).xyz",
        "texelFetch(layers, w, 0).x + texelFetch(layers, w, 0).x",
        "texelFetch(many[1], p + 1, 0).x + texelFetch(many[2], p, 0).x",
        "texelFetch(line, w.x, 0) + texelFetch(line, 1, 0)",
        "texelFetch(samples, p, 1).xy + texelFetch(samples, p, 2).xy",
        "texelFetch(combined, p, 1);",
        "textureGather(single, s, u);",
    ):
        assert read in code, (read, code)


@pytest.mark.parametrize("target", ["vulkan", "wgsl", "slang", "directx", "metal"])
def test_every_target_reads_the_textures(tmp_path, target):
    assert _translate(tmp_path, TEXTURES, target)


def test_typed_buffers_are_texel_buffers(tmp_path):
    code = _translate(tmp_path, BUFFERS, "cgl")
    assert "usamplerBuffer pairs;" in code and "samplerBuffer colours;" in code
    assert "imageBuffer result @format(unknown) @texel(float);" in code
    assert "uimageBuffer counters @format(r32ui);" in code
    assert "texelFetch(pairs, i.x).xy.y + texelFetch(pairs, 3).xy.x" in code
    assert "imageAtomicAdd(counters, 2, 3u)" in code
    assert "textureSize(pairs)" in code and "imageSize(result)" in code


@pytest.mark.parametrize("target", ["vulkan", "slang", "directx", "opengl"])
def test_targets_with_texel_buffers_write_them(tmp_path, target):
    code = _translate(tmp_path, BUFFERS, target)
    expected = {
        "vulkan": "OpTypeImage %\\d+ Buffer",
        "slang": "Buffer<uint4> pairs",
        "directx": "Buffer<uint4> pairs",
        "opengl": "usamplerBuffer pairs",
    }[target]
    assert re.search(expected, code), code


def test_status_and_clamp_operands(tmp_path):
    code = _translate(tmp_path, SPARSE, "cgl")
    for expected in (
        "textureResidency(textureOffsetClamp(t, s, u, ivec2(0), 0.5), crosstl_status_texel_0)",
        "textureResident(int(status))",
        "crosstl_status_texel_1.xy",
        "textureOffsetClamp(t, s, u, ivec2(1), 0.5) +",
        "textureOffsetClamp(t, s, u, ivec2(1), 0.5, 0.25)",
        "textureCompareOffsetClamp(depth, compare, u, 0.5, ivec2(1), 0.5)",
        "float crosstl_status_texel_3;",
        "texelFetchOffset(samples, ivec2(u), 1, ivec2(1))",
    ):
        assert expected in code, (expected, code)
    for target in ("vulkan", "slang", "directx", "metal"):
        assert _translate(tmp_path, SPARSE, target)
