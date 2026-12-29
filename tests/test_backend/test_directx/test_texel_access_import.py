"""Samples of multisample textures, texels of chosen mip levels and cleared structures in HLSL source."""

import re

import pytest

import crosstl
from crosstl.translator.codegen.lowering_refusals import LoweringRefused
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

LANGUAGES = {"directx": "hlsl", "opengl": "glsl", "vulkan": "spirv"}
SAMPLES = """
RWTexture2DMS<unorm float4> a : register(u1);
RWTexture2DMSArray<float2, 4> b : register(u2);
RWTexture2DMS<uint> c : register(u3);
Texture2DMS<float4> t : register(t0);
RWTexture2DMS<float4> several[3] : register(u5);
RWByteAddressBuffer o : register(u0);
struct S { float sample[2][2]; };

[numthreads(4, 2, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    int2 q = int2(id.xy);
    S s = (S)0;
    a.sample[2][q] = float4(1, 0, 0, 1);
    b.sample[1][int3(q, 1)] = a.sample[id.z][q].xy + t.sample[1][q].zw;
    b[int3(q, 0)] = float2(1, 2);
    o.Store(0, asuint(b[int3(q, 0)].x + a.Load(q, 3).y + t[q].x + s.sample[1][0]));
    c.sample[3][q] = 1u + c.sample[2][q];
    several[1].sample[2][q] = several[id.x].sample[1][q];
    several[0].sample[3][q].yz = float2(1, 2);
}
"""


def translated(tmp_path, source, target):
    path = tmp_path / "source.hlsl"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    language = LANGUAGES.get(target)
    if language is not None and validators.available(language):
        verdict = validators.validate(language, code, "compute")
        assert verdict.accepted, verdict.log[:800]
    return code


@pytest.mark.parametrize("target", LANGUAGES)
def test_samples_of_writable_textures(tmp_path, target):
    """``sample[s][texel]`` was read as an element of a member of the texture."""
    code = translated(tmp_path, SAMPLES, target)
    if target == "directx":
        assert "RWTexture2DMS<unorm float4> a" in code
        assert re.search(r"a\.sample\[2\]\[\w+\] = ", code)
    if target == "opengl":
        assert re.search(r"imageStore\(a, \w+, 2, ", code)


def test_samples_of_writable_textures_are_refused_in_metal(tmp_path):
    with pytest.raises((LoweringRefused, ValueError), match="(?i)multisample"):
        translated(tmp_path, SAMPLES, "metal")


@pytest.mark.parametrize("target", LANGUAGES)
def test_a_texel_of_a_chosen_level_keeps_its_components(tmp_path, target):
    source = """
Texture2D<float4> t : register(t0);
Texture2D<uint2> u : register(t1);
RWByteAddressBuffer o : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    o.Store4(0, asuint(t.mips[1][id.xy]));
    o.Store2(16, u.mips[2][id.xy]);
    o.Store(24, asuint(t.mips[1][id.xy].z));
}
"""
    code = translated(tmp_path, source, target)
    if target == "directx":
        assert "Store4(0" in code and "Store2(16" in code


@pytest.mark.parametrize("target", LANGUAGES)
def test_integer_texels_keep_their_type(tmp_path, target):
    """HLSL output took every texel for floats: stores were refused and overloads chosen wrongly."""
    source = """
Texture2D<uint2> u : register(t1);
Texture2D<int> w : register(t2);
Texture2DMS<uint4, 4> m : register(t3);
Buffer<uint4> b : register(t4);
SamplerState s : register(s0);
RWByteAddressBuffer o : register(u0);
uint2 twice(uint2 v) { return v * 2; }
float2 twice(float2 v) { return v * 0.5; }
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    o.Store2(0, u.mips[2][id.xy].yx);
    o.Store2(8, twice(u.Load(int3(id.xy, 1))));
    o.Store4(16, m.Load(id.xy, 1));
    o.Store4(32, b[id.x]);
    o.Store4(48, u.Gather(s, float2(0.5, 0.5)));
    o.Store(64, asuint(w.Load(int3(id.xy, 0))));
}
"""
    translated(tmp_path, source, target)


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_cleared_structure_with_arrays_of_arrays(tmp_path, target):
    source = """
struct S { float k[2][3]; float2 v[2]; float3x3 m; int n; };
RWStructuredBuffer<int> o : register(u0);
[numthreads(2, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    S s = (S)0;
    s.k[id.x][2 - id.x] += 5.0;
    s.v[1].y += 1.0;
    o[id.x * 2] = int(s.k[0][2] * 10.0 + s.k[1][1] + s.k[1][2] + s.m[2][1]);
    o[id.x * 2 + 1] = int(s.v[0].y + s.v[1].y) + s.n;
}
"""
    (result,) = kernel_values(tmp_path, source, target, [("i", [9] * 4)], 1, ".hlsl")
    assert result == [50, 1, 5, 1]


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "metal"])
def test_normalized_elements_of_textures(tmp_path, target):
    """``unorm float4`` was an unknown type to the passes."""
    source = """
RWTexture2D<unorm float4> image : register(u0);
Texture2D<snorm float2> t : register(t0);
[numthreads(4, 4, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    float4 before = image[id.xy];
    image[id.xy] = before * 0.5 + float4(t[id.xy], t.mips[1][id.xy]);
}
"""
    translated(tmp_path, source, target)


def test_the_status_of_images_with_fewer_components(tmp_path):
    source = """
RWTexture2D<float2> c : register(u1);
RWTexture3D<int> d : register(u2);
RWTexture2D<uint> e : register(u3);
RWByteAddressBuffer o : register(u0);
[numthreads(1, 1, 1)]
void main(int3 p : SV_DispatchThreadID) {
    uint first, second, third;
    float2 n = c.Load(p.xy, first);
    int k = d.Load(p, second);
    uint m = e.Load(p.xy, third);
    if (CheckAccessFullyMapped(first) && CheckAccessFullyMapped(second) && CheckAccessFullyMapped(third))
        o.Store4(0, uint4(asuint(n), asuint(k), m));
}
"""
    code = translated(tmp_path, source, "directx")
    assert re.search(r"float4\(c\.Load\(p\.xy, \w+\), 0\.0, 1\.0\)", code)
