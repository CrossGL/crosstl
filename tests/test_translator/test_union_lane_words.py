"""8- and 16-bit members of unions, vectors shorter than their union, and small constants of Metal blocks."""

import struct

import pytest

from .test_memory_views import _results, _translate

TARGETS = ("vulkan", "wgsl", "slang", "directx", "opengl")

UNIONS = """
#include <metal_stdlib>
using namespace metal;
struct Sphere {
    union { float4 data; float3 center; struct { float c[3]; float radius; }; };
    float sum() const { return data.w + center.y; }
};
struct Pair {
    union { half2 h; uint w; struct { ushort lo; uchar a; char b; }; };
};
kernel void k(device Sphere* spheres [[buffer(0)]], device Pair* pairs [[buffer(1)]],
              device float* outp [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    Sphere s = spheres[i];
    Pair p = pairs[i], q = pairs[i + 1], r = pairs[i + 2];
    s.center = float3(1, 2, i + 3);
    spheres[i] = s;
    outp[0] = s.sum() + s.radius;
    outp[1] = s.c[(i + 2) % 3];
    outp[2] = float(p.b) + float(p.a);
    p.lo = 7;
    p.h.y = 0.5h;
    q.h[(i + 1) % 2] = 1.5h;
    r.b -= 3;
    r.a += 250;
    pairs[i] = p;
    pairs[i + 1] = q;
    pairs[i + 2] = r;
    outp[3] = float(q.h.x) + float(q.h.y);
}
"""


def _words(*values):
    return [struct.unpack("<I", struct.pack("<f", value))[0] for value in values]


def _half(value):
    return struct.unpack("<H", struct.pack("<e", value))[0]


@pytest.mark.parametrize("target", TARGETS)
def test_union_lanes_share_their_words(tmp_path, target):
    pairs = [0xFE05_0001, _half(2.0) | _half(4.0) << 16, 0x010A_1234]
    spheres, pairs, outp = _results(
        tmp_path,
        target,
        UNIONS,
        ".metal",
        [_words(9.0, 9.0, 9.0, 8.0), pairs, _words(0.0, 0.0, 0.0, 0.0)],
    )
    assert spheres == _words(1.0, 2.0, 3.0, 8.0)
    assert pairs == [
        7 | _half(0.5) << 16,
        _half(2.0) | _half(1.5) << 16,
        0xFE04_1234,
    ]
    assert outp == _words(18.0, 3.0, 3.0, 3.5)


CONSTANTS = """
#include <metal_stdlib>
using namespace metal;
struct Args { float4 scale; half bias; };
struct Entry { float4 v; float s; bool flip; };
struct Table { Entry entries[2]; float q; bool z; };
kernel void k(constant Args& args [[buffer(0)]], constant Table& table [[buffer(1)]],
              device float* outp [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    outp[0] = args.scale.x + args.bias;
    outp[1] = table.entries[i].flip ? 1 : 2;
    outp[2] = table.entries[i + 1].flip ? table.entries[i + 1].s : table.q;
    outp[3] = table.z ? 1 : 2;
}
"""


@pytest.mark.parametrize("target", ("vulkan", "wgsl", "slang"))
def test_a_small_constant_is_read_without_the_bytes_behind_it(tmp_path, target):
    """The host fills one or two bytes of the member; the padding behind them may hold anything."""
    args = [*_words(1.0, 0.0, 0.0, 0.0), 0xBEEF << 16 | _half(0.25), 0, 0, 0]
    entry = [*_words(0.0, 0.0, 0.0, 0.0), *_words(5.0)]
    table = [*entry, 0xABCDEF00, 0, 0, *entry, 0xABCDEF01, 0, 0]
    table += [*_words(6.0), 0xFFFFFF00, 0, 0]
    *_, outp = _results(
        tmp_path,
        target,
        CONSTANTS,
        ".metal",
        [args, table, _words(0.0, 0.0, 0.0, 0.0)],
    )
    assert outp == _words(1.25, 2.0, 5.0, 2.0)


SWITCH = """
#include <metal_stdlib>
using namespace metal;
typedef enum Mode { kManual = 0, kKey, kCount } Mode;
constant uint mode [[function_constant(0)]];
kernel void k(device uint* outp [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    switch (mode + i) { case kKey: outp[i] = 1; break; case kManual: outp[i] = 2; break; default: outp[i] = 3; }
}
"""


def test_wgsl_case_values_have_the_type_of_the_switch(tmp_path):
    code = _translate(tmp_path, SWITCH, "wgsl", ".metal")
    assert "case u32(Mode_kKey): {" in code


VERTEX = """
#include <metal_stdlib>
using namespace metal;
constant float2 corners[3] = {float2(0), float2(1), float2(2)};
struct Out { float4 p [[position]]; float2 uv; };
vertex Out vs(ushort v [[vertex_id]]) { return {float4(corners[v], 0, 1), corners[v]}; }
fragment half4 fs(Out in [[stage_in]], ushort p [[primitive_id]], depth2d<float> d [[texture(0)]],
                  texture2d<half> t [[texture(1)]], sampler s [[sampler(0)]], sampler c [[sampler(1)]],
                  constant uchar& lod [[buffer(0)]]) {
    half lit = d.sample_compare(c, in.uv, half(0.5h * in.uv.x));
    return lit * p * t.sample(s, in.uv, level(lod));
}
"""


def test_slang_takes_wide_vertex_ids_and_half_references(tmp_path):
    code = _translate(tmp_path, VERTEX, "slang", ".metal")
    assert "Out vs(uint v_index : SV_VertexID)" in code
    assert "uint16_t v = uint16_t(crosstl_vertex_index(v_index));" in code
    assert code.count("uint16_t v") == 1
    assert "SampleCmp" in code and "SampleLevel" in code
