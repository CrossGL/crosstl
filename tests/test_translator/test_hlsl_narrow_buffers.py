"""HLSL buffers with minimum-precision members, which take 32 bits in memory, and with native 16-bit ones."""

import struct

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

MIN_PRECISION = """
typedef min16float2 real2;
struct Inner { min16int z[2]; };
struct P { min16int a; min16uint b; real2 m; float c; min10float t; Inner i; vector<min16float, 3> v; float w; };
StructuredBuffer<P> src : register(t0);
RWStructuredBuffer<float> dst : register(u1);
RWStructuredBuffer<min16int> whole : register(u2);
RWStructuredBuffer<vector<min16float, 2> > pairs : register(u3);
min16float2 twice(min16float2 x) { return x * 2; }
[numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
  uint n = id.x;
  P p = src[n];
  min16float2 q = twice(p.m);
  dst[n] = p.a + p.b + p.c + q.x + q.y + p.t + p.i.z[1] * 100 + p.v.z * 1000;
  whole[n] = p.a * 2;
  pairs[n] = q + pairs[n].yx;
}
"""
RECORD = struct.Struct("<iI2fff2i3f4x")


def _words(data):
    return ("I", list(struct.unpack(f"<{len(data) // 4}I", data)))


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_minimum_precision_takes_a_word_in_buffers(tmp_path, target):
    records = [
        (-3 - k, 7 + k, 0.5 + k, 2.0, 3.0, 0.25, 9, k + 1, 8.0, 8.0, 0.5 * k)
        for k in range(4)
    ]
    pairs = [float(k) for k in range(8)]
    _source, sums, whole, stored = kernel_values(
        tmp_path,
        MIN_PRECISION,
        target,
        [
            _words(b"".join(RECORD.pack(*record) for record in records)),
            ("f", [0.0] * 4),
            ("i", [0] * 4),
            ("f", pairs),
        ],
        4,
        ".hlsl",
    )
    assert sums == [
        a + b + c + 2 * (x + y) + t + 100 * z + 1000 * w
        for a, b, x, y, c, t, _z, z, _u, _v, w in records
    ]
    assert whole == [2 * record[0] for record in records]
    assert stored == [
        value
        for k, record in enumerate(records)
        for value in (2 * record[2] + pairs[2 * k + 1], 2 * record[3] + pairs[2 * k])
    ]


CONSTANTS = """
struct Light { min16float3 colour; float range; };
cbuffer Scene : register(b0) { min16float gain; min12int count; Light light; min16uint2 size; };
tbuffer Table : register(t1) { min10float first; float second; };
ConstantBuffer<Light> other : register(b1);
RWByteAddressBuffer raw : register(u1);
RWStructuredBuffer<float> dst : register(u0);
[numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
  min16float local = gain * light.colour.x;
  raw.Store<min16float2>(8, raw.Load<min16float2>(0));
  dst[id.x] = local + count + light.range + size.y + second + other.range;
}
"""


@pytest.mark.parametrize(
    "target, stored, computed",
    [
        ("directx", ["float gain;", "float3 colour;", "uint2 size;"], "local"),
        ("metal", ["float gain;", "packed_float3 colour;", "uint2 size;"], "half"),
    ],
)
def test_constant_buffers_hold_words(tmp_path, target, stored, computed):
    path = tmp_path / "shader.hlsl"
    path.write_text(CONSTANTS)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    for declaration in stored:
        assert declaration in code
    assert computed in code
    assert "half3 colour" not in code and "float16_t3" not in code
    if validators.available("hlsl" if target == "directx" else target):
        verdict = validators.validate("hlsl" if target == "directx" else target, code)
        assert verdict.accepted, verdict.log + code


NATIVE = """
struct P { int16_t a; uint16_t b; int16_t3 c; float16_t2 d; float e; int16_t f[3]; min16float g; };
cbuffer Scene : register(b0) { float16_t ca; uint16_t3 cb; float cc; };
RWStructuredBuffer<P> src : register(u0);
RWStructuredBuffer<int16_t> single : register(u1);
RWStructuredBuffer<uint16_t3> threes : register(u2);
RWStructuredBuffer<uint16_t4> fours : register(u3);
[numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
  uint i = id.x;
  P p = src[i];
  int16_t3 v = src[i].c + p.c;
  src[i].c = v;
  src[i].c += v;
  src[i].a += 3;
  single[i]++;
  threes[i] = uint16_t3(v) + cb;
  threes[i].y = 3;
  fours[i].xy = uint16_t2(v.xy);
  fours[i] *= fours[i];
  src[i].d *= ca;
  src[i + 1] = p;
}
"""


def test_metal_keeps_the_layout_of_16_bit_members(tmp_path):
    path = tmp_path / "shader.hlsl"
    path.write_text(NATIVE)
    code = crosstl.translate(str(path), backend="metal", format_output=False)
    record = code[code.index("struct P {") : code.index("};")]
    assert [line.strip() for line in record.splitlines()[1:]] == [
        "short a;",
        "ushort b;",
        "packed_short3 c;",
        "packed_half2 d;",
        "char _pad4[2];",
        "float e;",
        "short f[3];",
        "half g;",
    ]
    assert "half ca;\n    packed_ushort3 cb;\n    float cc;" in code
    for buffer in (
        "device short* single",
        "device packed_ushort3* threes",
        "device ushort4* fours",
    ):
        assert buffer in code
    if validators.available("metal"):
        verdict = validators.validate("metal", code)
        assert verdict.accepted, verdict.log + code


ARRAYS = """
cbuffer C : register(b0) {
  int16_t s[3]; uint16_t2 v[2]; float16_t3 h[2]; float c; int16_t2 grid[2][3];
  min16float tail[2]; int16_t last[2]; uint16_t after; bool b[2];
};
RWStructuredBuffer<float> dst : register(u0);
[numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
  uint i = id.x;
  dst[i] = s[i] + v[i].y + h[i].z + c + grid[1][i].x + tail[1] + last[i] + after + b[1];
}
"""


def test_metal_keeps_the_registers_of_16_bit_arrays(tmp_path):
    """Each element of a constant buffer's array starts a register of 16 bytes, and the last one is not filled up."""
    path = tmp_path / "shader.hlsl"
    path.write_text(ARRAYS)
    code = crosstl.translate(str(path), backend="metal", format_output=False)
    record = code[code.index("struct C {") :]
    record = record[: record.index("};")]
    assert [line.strip() for line in record.splitlines()[1:]] == [
        "array<short4, 2> s[3];",
        "array<ushort4, 2> v[2];",
        "crosstl_hlsl_cbuffer_half3_array2 h;",  # 22 bytes
        "char _pad3[2];",
        "float c;",
        "char _pad4[4];",
        "array<short4, 2> grid[2][3];",
        "array<half4, 2> tail[2];",
        "crosstl_hlsl_cbuffer_short_array2 last;",  # 18 bytes
        "ushort after;",
        "char _pad8[12];",
        "uint4 b[2];",
    ]
    assert "int(c.s[i][0].x)" in code and "int2(c.grid[1][i][0].xy).x" in code
    if validators.available("metal"):
        verdict = validators.validate("metal", code)
        assert verdict.accepted, verdict.log + code


METAL = """
#include <metal_stdlib>
using namespace metal;
struct P { short3 c; uchar4 e; };
void swap(device uchar4* q, threadgroup short3* t) { q[1] = q[0]; q->xy = q[2].zw; t[1] = t[0]; }
kernel void k(device P* src [[buffer(0)]], device packed_ushort3* threes [[buffer(1)]],
              device uchar4* q [[buffer(2)]], threadgroup short3* t [[threadgroup(0)]],
              uint i [[thread_position_in_grid]]) {
  threadgroup short2 shared[4];
  short3 v = src[i].c + short3(1);
  src[i].c += v;
  src[i].e.wz = q[i].xy;
  threes[i] = ushort3(v);
  threes[i] *= 2;
  shared[i] = v.xy;
  shared[i].yx = shared[0];
  swap(q, t);
}
"""


def test_metal_converts_what_narrow_vectors_store(tmp_path):
    """Metal has no implicit conversion from ``int3``, which the values are computed as, to ``short3``."""
    path = tmp_path / "kernel.metal"
    path.write_text(METAL)
    code = crosstl.translate(str(path), backend="metal", format_output=False)
    for store in (
        "src[i].c = short3(",
        "src[i].e.wz = uchar2(",
        "threes[i] = ushort3(",
        "shared[i] = short2(",
        "shared[i].yx = short2(",
        "q[1] = uchar4(",
        "(*q).xy = uchar2(",
        "t[1] = short3(",
    ):
        assert store in code, code
    assert "= int3(short3(src" not in code and "threes[i] = uint3(" not in code
    if validators.available("metal"):
        verdict = validators.validate("metal", code)
        assert verdict.accepted, verdict.log + code


MIXED = """
RWStructuredBuffer<float2> pairs : register(u0);
RWStructuredBuffer<int> out_ints : register(u1);
[numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
  uint n = id.x * 6;
  float16_t2 h = float16_t2(pairs[n]);
  int16_t2 k = int16_t2(h);
  float x = pairs[n].x;
  pairs[n + 1] = h + pairs[n];
  pairs[n + 2] = pairs[n] * h - k * pairs[n];
  pairs[n + 3] = lerp(h, pairs[n] * 3, 0.5);
  pairs[n + 4].x = max(h.x, x * 1.0001) + k.y * x;
  h *= pairs[n] + 0.25;
  pairs[n + 5] = h;
  int2 w = k + int2(1, 70000);
  out_ints[id.x * 3] = w.x;
  out_ints[id.x * 3 + 1] = w.y;
  out_ints[id.x * 3 + 2] = any(k < int2(2, 70000)) ? 1 : 0;
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_16_bit_vectors_meet_wider_ones(tmp_path, target):
    start = [2.0, -3.0] + [0.0] * 10
    pairs, integers = kernel_values(
        tmp_path, MIXED, target, [("f", start), ("i", [0] * 3)], 1, ".hlsl"
    )
    assert pairs[:8] == [2, -3, 4, -6, 0, 0, 4, -6]
    assert pairs[8] == pytest.approx(2 * 1.0001 - 6)
    assert pairs[10:] == [4.5, 8.25]
    assert integers == [3, 69997, 1]


BYTES = """
RWByteAddressBuffer raw : register(u0);
[numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
  min16float2 pair = raw.Load<min16float2>(0);
  min16int3 three = min16int3(raw.Load<min16int>(8), 5, -7);
  raw.Store<min16float2>(12, pair.yx);
  raw.Store(20, pair.x);
  raw.Store(24, three);
  raw.Store(36, three * three);
  raw.Store(48, asuint(raw.Load<float2>(0)));
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_byte_address_buffers_move_words(tmp_path, target):
    start = struct.pack("<2fi11I", 1.5, -4.0, -100, *[0] * 11)
    (words,) = kernel_values(tmp_path, BYTES, target, [_words(start)], 1, ".hlsl")
    data = struct.pack("<14I", *words)
    assert struct.unpack("<2fi", data[:12]) == (1.5, -4.0, -100)
    assert struct.unpack("<3f", data[12:24]) == (-4.0, 1.5, 1.5)
    assert struct.unpack("<6i", data[24:48]) == (
        -100,
        5,
        -7,
        10000,
        25,
        49,
    )
    assert data[48:] == data[:8]
