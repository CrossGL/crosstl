"""Metal as other compilers write it: library names in full, arguments without an index, typedefs of arrays of atomics.

naga, which wgpu and Firefox use, writes ``metal::select``, ``threadgroup T& tile`` without ``[[threadgroup(n)]]``,
``T value = {};`` for every local, integer arithmetic as nested ``as_type`` casts and ``as_type<packed_char4>(word)``.
"""

import re
import struct

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

_HEADER = "#include <metal_stdlib>\n#include <simd/simd.h>\nusing metal::uint;\n"
_KERNEL = (
    "kernel void run(device const float* in [[buffer(0)]], device float* out [[buffer(1)]], "
    "metal::uint3 id [[thread_position_in_grid]]) {"
)
INPUT = [float(k + 5) for k in range(16)]


def _bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


# Library functions and types with their namespace, and nothing imported.
QUALIFIED = _KERNEL + """
  metal::float2x2 m = metal::transpose(metal::float2x2(1.0f, 2.0f, 3.0f, 4.0f));
  out[0] = m[0].y; out[1] = metal::determinant(m); out[2] = metal::max(in[0], 1.0f);
  out[3] = float(metal::pack_float_to_unorm4x8(metal::float4(1.0f, 0.0f, 0.0f, 0.0f)));
  out[4] = metal::unpack_unorm4x8_to_float(0xff00u).y; out[5] = metal::popcount(7u);
  out[6] = metal::select(1.0f, 2.0f, in[0] > 1.0f); out[7] = metal::sign(-in[0]);
}
"""
QUALIFIED_VALUES = [3, -2, 5, 255, 1, 3, 2, -1]

# Neither the buffers nor the workgroup variables have an index: they are numbered in order.
WORKGROUP = """
struct Tile { float v[2]; };
kernel void run(device const float* in, device float* out, threadgroup Tile& tile,
                threadgroup metal::atomic_int& cell, uint i [[thread_position_in_grid]],
                uint lane [[thread_index_in_threadgroup]]) {
  if (lane == 0) { tile = {}; metal::atomic_store_explicit(&cell, 3, metal::memory_order_relaxed); }
  metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  tile.v[1] += in[0]; int old = metal::atomic_fetch_add_explicit(&cell, 2, metal::memory_order_relaxed);
  metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  out[0] = tile.v[1]; out[1] = old + 10 * metal::atomic_load_explicit(&cell, metal::memory_order_relaxed);
}
"""
WORKGROUP_VALUES = [5, 53]

# An empty list is zero: a matrix, a matrix in a structure, one column, an array of them.
EMPTY = (
    """
struct S { metal::float2x2 m; float k; };
"""
    + _KERNEL
    + """
  metal::float2x2 a = {}; metal::float3x4 b{}; S s = {}; S t = { {}, in[0] };
  metal::float2x2 u[2] = {}; auto q = metal::float3x3{}; metal::float2x2 d = { metal::float2(1.0f, 2.0f), {} };
  out[0] = a[0].x + a[1].y + b[2].w; out[1] = s.m[1].x + s.k; out[2] = t.m[0].x + t.k;
  out[3] = u[1][0].y + q[2].z; out[4] = d[0].y + d[1].y; a[1] = metal::float2(in[1]); out[5] = a[1].y;
}
"""
)
EMPTY_VALUES = [0, 0, 5, 0, 2, 6]

# The bytes and halves of a word.
BYTES = (
    """
typedef metal::packed_uchar4 bytes4;
struct P { metal::packed_char4 c; metal::packed_float3 f; metal::packed_uchar3 t; uchar z; };
"""
    + _KERNEL
    + """
  uint w = 0x80ff0205u + uint(in[0]);
  int4 a = int4(as_type<metal::packed_char4>(w)); metal::uint4 b = metal::uint4(as_type<metal::packed_uchar4>(w));
  out[0] = a.x; out[1] = a.w; out[2] = b.w;
  metal::packed_char4 p = as_type<metal::packed_char4>(w); metal::packed_char4 q = as_type<metal::packed_char4>(~w);
  out[3] = p[0] * q[0] + p[3] * q[3]; out[4] = float(as_type<uint>(p) == w);
  out[5] = as_type<metal::packed_short2>(w).y; out[6] = as_type<metal::packed_ushort2>(w).y;
  P r; r.c = as_type<metal::packed_char4>(w); r.z = 1; out[7] = r.c[3]; out[8] = as_type<bytes4>(w)[3];
  r.f = as_type<metal::packed_float3>(metal::packed_uint3(0x3f800000u, 0x40000000u, w)); out[9] = r.f[1];
  r.t = as_type<metal::packed_uchar3>(metal::packed_char3(-1, 2, -3)); out[10] = r.t[2];
  metal::packed_half2 h = as_type<metal::packed_half2>(0x40003c00u); out[11] = h[1] + h.x;
}
"""
)
BYTES_VALUES = [10, -128, 128, -16366, 1, -32513, 33023, -128, 128, 2, 253, 3]

# Conditions made from vectors of comparisons.
CONDITIONS = _KERNEL + """
  metal::int2 r = metal::int2(int(in[0]) - 5, 3); metal::int2 l = metal::int2(int(in[1]), 7); bool z = in[2] > 100.0f;
  metal::int2 a = metal::select(r, 1, (l == (-2147483647 - 1) & r == -1) | (r == 0)); out[0] = a.x; out[1] = a.y;
  metal::int2 b = metal::select(r, 1, (l > 3) ^ (r > 0)); out[2] = b.x; out[3] = b.y;
  metal::float3 c = metal::select(metal::float3(1.0f), metal::float3(2.0f, 3.0f, 4.0f),
    ((metal::int3(in[0]) == 5) & (metal::int3(1, 2, 3) == 2)) | (metal::int3(1, 2, 3) == 3));
  out[4] = c.x; out[5] = c.y; out[6] = c.z;
  out[7] = metal::select(metal::float2(1.0f), metal::float2(2.0f), (l > 3) & z).x;
  metal::bool2 k = (l > 3) | (r > 0); out[8] = metal::select(metal::int2(1), metal::int2(2), k & (l == 6)).x;
}
"""
CONDITIONS_VALUES = [1, 3, 1, 3, 1, 3, 4, 1, 2]

CASES = {
    "qualified": (QUALIFIED, QUALIFIED_VALUES),
    "workgroup": (WORKGROUP, WORKGROUP_VALUES),
    "empty": (EMPTY, EMPTY_VALUES),
    "bytes": (BYTES, BYTES_VALUES),
    "conditions": (CONDITIONS, CONDITIONS_VALUES),
}


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("case", CASES)
def test_values(tmp_path, case, target):
    source, expected = CASES[case]
    buffers = [("f", INPUT), ("f", [0.0] * len(expected))]
    values = kernel_values(tmp_path, _HEADER + source, target, buffers, 1)
    assert values[1] == expected


# Atomic numbers in arrays that are given by reference, and beside vectors in a structure.
ATOMICS = _HEADER + """
struct S { metal::atomic_uint n; metal::float3 q; float r; float m[3]; metal::atomic<int> k[2]; metal::atomic_float f; };
struct T { uchar a; metal::atomic_uint b; S s; };
typedef metal::atomic_int cells[4];
kernel void run(device float* out [[buffer(0)]], device T& t [[buffer(1)]], device cells& c [[buffer(2)]],
                device metal::atomic_int (&d)[4] [[buffer(3)]], metal::uint3 id [[thread_position_in_grid]]) {
  out[0] = sizeof(S); out[1] = sizeof(T); out[2] = alignof(S); out[3] = sizeof(metal::atomic_uint) + 10 * sizeof(t.s.k);
  metal::atomic_store_explicit(&t.b, 9u, metal::memory_order_relaxed);
  metal::atomic_fetch_add_explicit(&t.s.k[1], 5, metal::memory_order_relaxed);
  t.s.q = metal::float3(4.0f, 5.0f, 6.0f); t.s.r = 1.0f; t.a = 3;
  metal::atomic_fetch_add_explicit(&c[id.x], 1, metal::memory_order_relaxed);
  metal::atomic_fetch_add_explicit(&d[id.x + 2], 7, metal::memory_order_relaxed);
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_atomics_have_the_size_of_their_value(tmp_path, target):
    buffers = [("f", [0.0] * 4), ("I", [0] * 24), ("i", [3] * 4), ("i", [4] * 4)]
    sizes, words, cells, others = kernel_values(tmp_path, ATOMICS, target, buffers, 1)
    assert sizes == [64, 80, 16, 84]
    # `s` starts at byte 16, its `q` 16 bytes later; `r` follows the 16 bytes of `q`.
    expected = {
        0: 3,
        1: 9,
        8: _bits(4.0),
        9: _bits(5.0),
        10: _bits(6.0),
        12: _bits(1.0),
        17: 5,
    }
    assert {index: word for index, word in enumerate(words) if word} == expected
    assert cells == [4, 3, 3, 3]
    assert others == [4, 4, 11, 4]


# A compare-exchange that fails writes the value it found to its argument, here a parameter.
EXCHANGE = _HEADER + """
int plain(int a) { a += 2; return a; }
int exchange(device metal::atomic_int& cell, int expected, int value) {
  bool done = metal::atomic_compare_exchange_weak_explicit(&cell, &expected, value, metal::memory_order_relaxed,
                                                           metal::memory_order_relaxed);
  return done ? expected + 100 : expected;
}
kernel void run(device metal::atomic_int* cells [[buffer(0)]], device int* out [[buffer(1)]],
                metal::uint3 id [[thread_position_in_grid]]) {
  out[0] = exchange(cells[0], 6, 9); out[1] = exchange(cells[1], 7, 9); out[2] = plain(3);
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_compare_exchange_writes_the_parameter_it_is_given(tmp_path, target):
    cells, out = kernel_values(
        tmp_path, EXCHANGE, target, [("i", [7, 7]), ("i", [0] * 3)], 1
    )
    assert cells == [7, 9]
    assert out == [7, 107, 5]


def _translated(tmp_path, source, target):
    path = tmp_path / "shader.metal"
    path.write_text(_HEADER + source)
    return crosstl.translate(str(path), backend=target, format_output=False)


FRAGMENT = """
struct V { float4 position [[position]]; metal::float2 uv; };
fragment metal::float4 shade(V v [[stage_in]]) {
  if (v.uv.x < 0.5f) { metal::discard_fragment(); }
  return metal::float4(metal::dfdx(v.uv.x), metal::dfdy(v.uv.y), metal::fwidth(v.uv.x), 1.0f);
}
"""


@pytest.mark.parametrize(
    "target, words",
    [
        ("directx", r"discard;.*ddx\(.*ddy\(.*fwidth\("),
        ("opengl", r"discard;.*dFdx\(.*dFdy\(.*fwidth\("),
        ("slang", r"discard;.*ddx\(.*ddy\(.*fwidth\("),
        ("wgsl", r"discard;.*dpdx\(.*dpdy\(.*fwidth\("),
        ("vulkan", r"OpKill.*OpDPdx.*OpDPdy.*OpFwidth"),
    ],
)
def test_fragment_functions_with_their_namespace(tmp_path, target, words):
    assert re.search(words, _translated(tmp_path, FRAGMENT, target), re.S)


TEXTURES = """
struct Shape { uint levels; };
kernel void run(metal::texture2d<float> t [[texture(0)]], metal::texture2d_ms<float> m [[texture(1)]],
                device uint* out [[buffer(0)]], metal::uint3 id [[thread_position_in_grid]]) {
  uint levels = t.get_num_mip_levels(); Shape s; s.levels = t.get_num_mip_levels();
  out[0] = levels - 1; out[1] = m.get_num_samples(); out[2] = metal::max(s.levels, t.get_width());
}
"""


def test_slang_stores_the_counts_of_a_texture_in_unsigned_numbers(tmp_path):
    code = _translated(tmp_path, TEXTURES, "slang")
    assert re.search(r"uint levels = uint\(\w*textureQueryLevels\w*\(t\)\);", code)
    assert re.search(r"out_\[1\] = uint\(\w*textureSamples\w*\(m\)\);", code)
