"""bfloat16 arithmetic and storage in WGSL and Slang output, which have no such type to compute in."""

from __future__ import annotations

import struct

import pytest

import crosstl
from tests.test_translator.test_memory_views import _results

KERNEL = """#include <metal_stdlib>
using namespace metal;
struct Pair { bfloat a; bfloat b; };
static bfloat twice(bfloat v) { return v + v; }
static void add_to(device bfloat& to, bfloat v) { to += v; }
template <typename T> static T blend(T a, T b, T t) { return a * (T(1) - t) + b * t; }
kernel void run(device bfloat* x [[buffer(0)]], device float* o [[buffer(1)]], constant bfloat& k [[buffer(2)]],
                uint i [[thread_position_in_grid]]) {
  bfloat a = x[0], b = x[1];
  o[0] = float(a + b);
  o[1] = float(a * b);
  o[2] = float(a / b);
  o[3] = float(a - b * k);
  a += 0.3f;
  o[4] = float(a);
  o[5] = float(sqrt(b));
  o[6] = float(twice(b)) + 0.1f;
  Pair p = {a, bfloat(0.1f)};
  p.b *= p.a;
  o[7] = float(p.b);
  bfloat many[3] = {a, b, bfloat(3)};
  many[1]++;
  o[8] = float(many[i + 1]);
  bfloat3 v = bfloat3(a, b, 1.1bf);
  o[9] = float(dot(float3(v), float3(1)));
  o[10] = float(as_type<ushort>(b));
  o[11] = float(as_type<bfloat>(ushort(0x4049)));
  half h = half(b);
  o[12] = float(h * 3.0h);
  o[13] = float(bfloat(12345678));
  o[14] = b > a ? 1.0f : 2.0f;
  o[15] = float(blend(a, b, bfloat(0.25)));
  x[2] = bfloat(1.0f / 3.0f);
  x[3] = x[2] + x[0];
  x[3] -= bfloat(1);
  add_to(x[4], b);
}
"""


def _bits(value):
    word = struct.unpack("<I", struct.pack("<f", value))[0]
    return (word + 0x7FFF + ((word >> 16) & 1)) >> 16


def _round(value):
    return struct.unpack("<f", struct.pack("<I", _bits(value) << 16))[0]


A, B, K = _round(1.7), _round(2.3), _round(0.7)
A2 = _round(A + _round(0.3))


def _expected():
    r = _round
    third = r(1 / 3)
    outputs = [
        r(A + B),
        r(A * B),
        r(A / B),
        r(A - r(B * K)),
        A2,
        r(B**0.5),
        r(B + B) + 0.1,
        r(r(0.1) * A2),
        r(B + 1),
        A2 + B + r(1.1),
        float(_bits(B)),
        3.140625,
        r(B) * 3.0,
        r(12345678.0),
        1.0 if B > A2 else 2.0,
        r(r(A2 * r(1 - 0.25)) + r(B * 0.25)),
    ]
    return outputs, [A, B, third, r(r(third + A) - 1), r(0.5 + B)]


@pytest.mark.parametrize("target", ["vulkan", "wgsl", "slang"])
def test_bfloat16_operations_round_once(tmp_path, target):
    outputs, stored = _expected()
    values = [A, B, 0.0, 0.0, 0.5]
    if target == "wgsl":
        words = [struct.unpack("<I", struct.pack("<f", v))[0] for v in values]
        uniform = [struct.unpack("<I", struct.pack("<f", K))[0], 0, 0, 0]
    else:
        halves = [_bits(v) for v in values] + [0]
        words = [halves[n] | halves[n + 1] << 16 for n in (0, 2, 4)]
        uniform = [_bits(K), 0, 0, 0]
    memory, results, _ = _results(
        tmp_path, target, KERNEL, ".metal", [words, [0] * 16, uniform]
    )
    read = [struct.unpack("<f", struct.pack("<I", word))[0] for word in results]
    assert read == pytest.approx(outputs, rel=1e-6)
    if target == "wgsl":
        kept = [struct.unpack("<f", struct.pack("<I", word))[0] for word in memory]
    else:
        halves = [half for word in memory for half in (word & 0xFFFF, word >> 16)][:5]
        kept = [struct.unpack("<f", struct.pack("<I", h << 16))[0] for h in halves]
    assert kept == stored


STORED = """#include <metal_stdlib>
using namespace metal;
typedef matrix<bfloat, 4, 4> bfloat4x4;
struct Pair { bfloat a; bfloat b; };
template <typename M> void read(device const bfloat4x4* from, thread M& to) { to = (M)(*from); }
kernel void run(device const bfloat4x4* m [[buffer(0)]], device float* o [[buffer(1)]],
                device Pair* p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  float4x4 wide;
  bfloat4x4 same;
  read(m, wide);
  read(m + 1, same);
  for (short k = 0; k < 16; k++) o[k] = wide[k / 4][k % 4] + float(same[k / 4][k % 4]);
  p[0].a = p[1].b * same[0].y;
  p[0].b = same[3][3];
}
"""


@pytest.mark.parametrize("target", ["vulkan", "slang"])
def test_matrices_and_structures_in_memory_keep_their_layout(tmp_path, target):
    values = [float(n) for n in range(32)]
    words = [_bits(values[n]) | _bits(values[n + 1]) << 16 for n in range(0, 32, 2)]
    pairs = [0, _bits(3.0) << 16]
    _, results, pairs = _results(
        tmp_path, target, STORED, ".metal", [words, [0] * 16, pairs]
    )
    read = [struct.unpack("<f", struct.pack("<I", word))[0] for word in results]
    assert read == [values[k] + values[16 + k] for k in range(16)]
    kept = [
        struct.unpack("<f", struct.pack("<I", half << 16))[0]
        for half in (pairs[0] & 0xFFFF, pairs[0] >> 16)
    ]
    assert kept == [51.0, 31.0]


@pytest.mark.parametrize("target", ["cuda", "rust", "wgsl"])
def test_bfloat16_matrices_translate(tmp_path, target):
    path = tmp_path / "m.metal"
    path.write_text(STORED)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "matrix<" not in code


@pytest.mark.parametrize("target", ["vulkan", "slang", "wgsl", "directx", "opengl"])
def test_a_bfloat16_reference_is_a_buffer(tmp_path, target):
    path = tmp_path / "r.metal"
    path.write_text("""#include <metal_stdlib>
using namespace metal;
kernel void fill(device const bfloat& value [[buffer(0)]], device bfloat* o [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) { o[i] = value; }
""")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    declaration = {
        "vulkan": "NonWritable",
        "slang": "[[vk::binding(0, 0)]] StructuredBuffer<uint16_t> value",
        "wgsl": "var<storage, read> value: array<f32>;",
        "directx": "StructuredBuffer<uint16_t> value : register(t0);",
        "opengl": "layout(std430, binding = 0) readonly buffer",
    }[target]
    assert declaration in code
    assert "OpVariable %_ptr_Input_ushort" not in code


VIEWED = """#include <metal_stdlib>
using namespace metal;
typedef matrix<bfloat, 4, 4> bfloat4x4;
template <typename M> void read(device const bfloat4x4* from, thread M& to) { to = (M)(*from); }
kernel void run(device const uchar* bytes [[buffer(0)]], device float* o [[buffer(1)]],
                device const uint* skipped [[buffer(2)]]) {
  device const bfloat4x4* m = (device const bfloat4x4*)(bytes + skipped[0]);
  for (short k = 0; k < 16; k++) o[k] = 0;
  for (int n = 0; n < 2; n++) {
    float4x4 wide;
    bfloat4x4 same;
    read(m, wide);
    read(m, same);
    for (short k = 0; k < 16; k++) o[k] += wide[k / 4][k % 4] + float(same[k / 4][k % 4]);
    m += 1;
  }
}
"""


@pytest.mark.parametrize("target", ["vulkan", "slang", "wgsl"])
def test_matrices_are_read_through_a_pointer_to_bytes(tmp_path, target):
    values = [float(n) for n in range(34)]
    words = [_bits(values[n]) | _bits(values[n + 1]) << 16 for n in range(0, 34, 2)]
    _, results, _ = _results(
        tmp_path, target, VIEWED, ".metal", [words, [0] * 16, [4, 0, 0, 0]]
    )
    read = [struct.unpack("<f", struct.pack("<I", word))[0] for word in results]
    assert read == [2 * (values[2 + k] + values[18 + k]) for k in range(16)]


SELECTED = """#include <metal_stdlib>
using namespace metal;
template <typename T> T relu(T x) { return x < 0 ? 0 : x; }
template <typename T> T low(T x) { return x < 0 ? x : -1; }
kernel void run(device const bfloat* a [[buffer(0)]], device float* o [[buffer(1)]],
                uint i [[thread_index_in_threadgroup]]) {
  for (uint k = 0; k < 2; k++) { o[2 * k] = relu(a[k]); o[2 * k + 1] = low(a[k]); }
}
"""


@pytest.mark.parametrize("target", ["vulkan", "directx", "slang"])
def test_a_selection_between_a_bfloat16_and_an_integer_literal(tmp_path, target):
    words = [_bits(-2.5) | _bits(3.0) << 16]
    _, results = _results(tmp_path, target, SELECTED, ".metal", [words, [0] * 4])
    assert [struct.unpack("<f", struct.pack("<I", word))[0] for word in results] == [
        0,
        -2.5,
        3,
        -1,
    ]
