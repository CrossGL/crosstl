"""Unions with 64-bit members, with a starting value, or with less alignment than their size, on targets without unions.

The expected values are what clang computes from the same functions, or follow from the bytes.
"""

import struct

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

HEADER = """
#include <metal_stdlib>
using namespace metal;
union Words { ulong whole; struct { uint low, high; } halves; ushort lanes[4]; uchar bytes[8]; };
"""

CASES = HEADER + """
union Signed { long number; int2 parts; };
struct Pair { ulong first; long second; };
union Block { ulong2 vector; ulong each[2]; Pair pair; uint words[4]; };
struct Item { uint tag; Words value; };
static uint high(ulong value) { Words w; w.whole = value; return w.halves.high; }
static ulong join(uint a, uint b) { Words w; w.halves.low = a; w.halves.high = b; return w.whole; }
static ulong next(thread ulong& state) { state = state * 6364136223846793005ul + 1ul; return state; }
static uint run(uint a, uint b, uint kind) {
  ulong value = join(a, b);
  Words w = { value };
  Block k;
  k.words[0] = a; k.words[1] = b; k.words[2] = a ^ b; k.words[3] = a + b;
  Signed s;
  switch (kind) {
    case 0: return high(value * 3ul);
    case 1: w.whole += 0xFFFFFFFFul; w.whole <<= 3; return w.halves.low ^ w.halves.high;
    case 2: w.whole++; w.lanes[2] = ushort(a); return high(w.whole) + w.halves.low;
    case 3: s.number = -long(a); return uint(s.parts.x) ^ uint(s.parts.y);
    case 4: s.parts = int2(int(a), -1); s.number /= 3; return uint(s.number) + uint(s.number >> 32);
    case 5: k.vector.y = value; return k.words[2] + 3 * k.words[3] + k.words[0];
    case 6: k.vector = ulong2(value * 5ul, value); return k.words[1] ^ k.words[2];
    case 7: k.each[1] -= k.each[0]; return k.words[2] ^ k.words[3];
    case 8: { ulong sum = 0; for (uint i = 0; i < 2; i++) sum = sum * 7ul + k.each[(a + i) & 1u]; return high(sum) ^ uint(sum); }
    case 9: { Pair p = k.pair; p.second -= 9; k.pair = p; return k.words[2] + k.words[3]; }
    case 10: { k.pair.first = value ^ 0xF0F0F0F0F0ul; k.pair.second = -1; return k.words[1] + k.words[3] + uint(k.vector.x); }
    case 11: { ulong2 v = k.vector * 3ul; return high(v.x) + high(v.y); }
    case 12: { Words c = w; c.whole = ~c.whole; w = c; return w.bytes[5] + 256u * w.bytes[0]; }
    case 13: { ulong state = w.whole; uint r = high(next(state)); w.whole = state; return r ^ w.halves.low; }
    case 14: { Item items[2]; items[0].value.whole = value; items[1] = items[0]; items[1].value.whole |= 1ul; return items[1].value.halves.low + items[0].value.halves.high; }
    default: return uint(w.whole > 0x100000000ul) + uint(popcount(w.whole)) + (k.each[0] == k.vector.x ? 100u : 0u);
  }
}
kernel void values(const device uint* in [[buffer(0)]], device uint* out [[buffer(1)]],
                   uint3 group [[threadgroup_position_in_grid]]) {
  uint pair = group.x / 16;
  out[group.x] = run(in[2 * pair], in[2 * pair + 1], group.x % 16);
}
"""

# What clang++ prints for the three pairs of words below, sixteen cases each.
RESULTS = [
    27,
    112,
    11,
    4,
    2863311532,
    37,
    40,
    2,
    50,
    17,
    4042322413,
    69,
    64255,
    338708117,
    14,
    105,
    5,
    4294967151,
    65505,
    4294967279,
    4294967290,
    4294967267,
    4294967289,
    4294967281,
    126,
    4294967257,
    252645360,
    4294967258,
    4095,
    581154484,
    4294967282,
    130,
    3493240016,
    1145324592,
    2901454065,
    305419895,
    2965118162,
    4104079808,
    394529992,
    1684038760,
    4025329705,
    897170919,
    2105640071,
    3607772425,
    34593,
    2205369708,
    2901489001,
    133,
]
PAIRS = (5, 9, 0xFFFFFFF0, 1, 0x12345678, 0x9ABCDEF0)


def _bits(*values):
    return struct.unpack(f"<{len(values)}I", struct.pack(f"<{len(values)}f", *values))


def _halves(*values):
    """The words of 64-bit integers, the lower half first."""
    return struct.unpack(
        f"<{2 * len(values)}I",
        struct.pack(f"<{len(values)}Q", *(v % 2**64 for v in values)),
    )


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_64_bit_members_share_their_bytes(tmp_path, target):
    out = kernel_values(tmp_path, CASES, target, [("I", PAIRS), ("I", (0,) * 48)], 48)[
        1
    ]
    assert list(out) == RESULTS


BUFFERS = HEADER + """
struct Pair { ulong first; long second; };
union Block { Pair pair; uint words[4]; };
struct Item { uint tag; Words value; };
kernel void values(const device uint* in [[buffer(0)]], device uint* out [[buffer(1)]], device Words* w [[buffer(2)]], device Item* items [[buffer(3)]], device Block* blocks [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]]) {
  threadgroup Words shared;
  shared.whole = (ulong(in[1]) << 32) | in[0];
  w[0].whole = shared.whole * 3ul;
  w[1].whole += ulong(in[1]) << 31;
  w[2] = w[0];
  w[2].halves.low = 5;
  w[3].lanes[3] = 9;
  items[0].tag = w[1].halves.high;
  items[0].value.whole = w[0].whole + 1ul;
  items[1].value = w[1];
  blocks[0].pair.second = -long(in[0]);
  blocks[0].pair.first = blocks[1].pair.first ^ 0xFF00000000ul;
  Block b = blocks[0];
  b.pair.first++;
  blocks[2] = b;
  out[0] = uint(blocks[0].pair.second < 0) + shared.halves.high;
  out[1] = blocks[2].words[0] + blocks[2].words[1];
}
"""


@pytest.mark.parametrize("target", ["directx", "opengl", "slang", "vulkan", "wgsl"])
def test_buffers_and_group_memory_hold_64_bit_members(tmp_path, target):
    low, high = 0xFFFFFFF0, 0x12345678
    shared = high << 32 | low
    words = [shared * 3 % 2**64, 7 + (high << 31), 0, 9 << 48]
    words[2] = words[0] >> 32 << 32 | 5
    other = 0x1122334455667788
    first = other ^ 0xFF00000000
    buffers = [
        ("I", (low, high)),
        ("I", (0, 0)),
        ("I", _halves(0, 7, 0, 0)),
        ("I", (0,) * 8),
        ("I", (0,) * 4 + _halves(other, 0) + (0,) * 4),
    ]
    out, held, items, blocks = kernel_values(tmp_path, BUFFERS, target, buffers, 1)[1:]
    assert list(out) == [1 + high, sum(_halves(first + 1)) % 2**32]
    assert tuple(held) == _halves(*words)
    assert tuple(items) == (
        *(words[1] >> 32, 0, *_halves(words[0] + 1)),
        *(0, 0, *_halves(words[1])),
    )
    assert tuple(blocks) == _halves(first, -low, other, 0, first + 1, -low)


WEAKLY_ALIGNED = """
#include <metal_stdlib>
using namespace metal;
union Vec { float f[4]; struct { float x, y, z, w; } s; struct { packed_float3 xyz; float t; } p; };
union Wide { struct { ulong low, high; } q; uint words[4]; };
union Tail { struct { ushort a, b, c, d; } s; float f[2]; };
struct Node { uint kind; Vec v; Tail t; };
static Vec scaled(Vec v, float k) { for (int i = 0; i < 4; i++) v.f[i] *= k; return v; }
static Wide twice(Wide w) { ulong carry = w.q.low >> 63; w.q.low <<= 1; w.q.high = (w.q.high << 1) | carry; return w; }
static float total(const thread Vec& v) { return v.s.x + 10.0f * v.s.y + 100.0f * v.p.xyz.z + 1000.0f * v.p.t; }
kernel void values(const device uint* in [[buffer(0)]], device uint* out [[buffer(1)]], device Vec* vecs [[buffer(2)]], device Node* nodes [[buffer(3)]], device Wide* wides [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]]) {
  Vec v = vecs[0];
  Vec w = scaled(v, 2.0f);
  vecs[1] = w;
  out[0] = uint(total(w));
  Node n = nodes[0];
  n.v = scaled(n.v, 3.0f);
  n.kind += 1;
  n.t.s.b = 7;
  nodes[1] = n;
  out[1] = uint(total(nodes[1].v)) + nodes[1].t.s.b;
  Wide x = twice(wides[0]);
  wides[1] = x;
  out[2] = x.words[2];
  threadgroup Vec shared;
  shared = w;
  out[3] = uint(shared.s.w);
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_union_keeps_its_bytes_with_less_alignment_than_its_size(tmp_path, target):
    vector, held = (1.0, 2.0, 3.0, 4.0), (2.0, 1.0, 1.0, 2.0)
    number = (0x80000001, 0xF0000000, 5, 6)
    node = (41, *_bits(*held), 0x00020001, 0x00040003)
    buffers = [
        ("I", (0,) * 4),
        ("I", (0,) * 4),
        ("I", _bits(*vector) + (0,) * 4),
        ("I", node + (0,) * 7),
        ("I", number + (0,) * 4),
    ]
    out, vectors, nodes, wides = kernel_values(
        tmp_path, WEAKLY_ALIGNED, target, buffers, 1
    )[1:]
    doubled = (2, 0xE0000001, 11, 12)
    assert list(out) == [2 * 4321, 3 * 2112 + 7, 11, 8]
    assert tuple(vectors) == _bits(*vector, *(2 * value for value in vector))
    tripled = _bits(*(3 * value for value in held))
    assert tuple(nodes) == (*node, 42, *tripled, 0x00070001, 0x00040003)
    assert tuple(wides) == number + doubled


INITIALIZERS = """
#include <metal_stdlib>
using namespace metal;
union Words { uint2 whole; struct { uint low, high; } halves; ushort lanes[4]; };
union Plain { uint2 whole; ushort lanes[4]; };
union Two { uint whole; struct { ushort a, b; } p; };
kernel void k(device uint* o [[buffer(0)]], const device uint* i [[buffer(1)]], uint g [[thread_position_in_grid]]) {
  uint2 v = uint2(i[0], i[1]);
  Words w = { v };
  Words x = w;
  Plain p = { v };
  Two t = { i[2] };
  Plain q{};
  o[0] = w.halves.high + x.halves.low + p.lanes[2] + t.p.b + q.lanes[1];
}
struct Item { uint tag; Words value; };
union Four { float f[4]; float4 v; };
static Words made(uint2 v) { return Words{v}; }
kernel void k2(device uint* o [[buffer(0)]], const device uint* i [[buffer(1)]], uint g [[thread_position_in_grid]]) {
  Item it = { 3, { uint2(i[0], i[1]) } };
  Words list[2] = { { uint2(i[2]) }, { uint2(7) } };
  Four f = { { 1.0f, 2.0f, float(i[0]), 4.0f } };
  Words c = made(uint2(9, i[1]));
  Item z = {};
  o[1] = it.tag + it.value.halves.high + list[1].lanes[0] + list[0].halves.low + uint(f.v.z) + c.lanes[0] + z.value.halves.low;
}
"""


@pytest.mark.parametrize("entry", ["k", "k2"])
@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_starting_value_is_the_first_member(tmp_path, target, entry):
    given = (0x00010002, 0x00030004, 0x00050006)
    source = INITIALIZERS.partition(
        "kernel void k2" if entry == "k" else "kernel void k("
    )
    kernel = source[0]
    if entry == "k2":
        kernel += "struct Item" + source[2].partition("struct Item")[2]
    out = kernel_values(tmp_path, kernel, target, [("I", (0, 0)), ("I", given)], 1)[0]
    if entry == "k":
        assert out[0] == given[1] + given[0] + (given[1] & 0xFFFF) + (given[2] >> 16)
    else:
        assert out[1] == 3 + given[1] + 7 + given[2] + given[0] + 9


def test_hlsl_sets_the_words_of_a_union_once(tmp_path):
    path = tmp_path / "kernel.metal"
    path.write_text(INITIALIZERS)
    code = crosstl.translate(str(path), backend="directx", format_output=False)
    assert "Words w = cgl_Words_of(v);" in code
    assert "q.CrossGLUnionStorage = uint2(0u, 0u);" in code
    assert ".whole" not in code and ".halves" not in code


DOUBLES = """
union Bits { double number; long long whole; unsigned words[2]; };
struct Halves { int low; int high; };
union Mixed { double d; Halves h; float f[2]; };
__device__ inline unsigned top(double x) { Bits b; b.number = x; return b.words[1]; }
__global__ void k(const unsigned* in, unsigned* out) {
  int g = blockIdx.x;
  Bits b;
  b.words[0] = in[0]; b.words[1] = in[1];
  if (g == 0) out[g] = top(b.number * 2.0);
  if (g == 1) { b.number += 1.0; out[g] = b.words[0] ^ b.words[1]; }
  if (g == 2) { b.whole |= 1; out[g] = b.words[0]; }
  if (g == 3) { Mixed m; m.d = b.number; m.h.high -= 1 << 20; out[g] = (unsigned)(m.d * 8.0); }
  if (g == 4) { Bits c = { 0.5 }; out[g] = c.words[1]; }
  if (g == 5) { Mixed m = { b.number }; m.f[0] = 1.0f; b.number = m.d; out[g] = b.words[0]; }
  if (g == 6) { b.whole = (long long)b.number; out[g] = b.words[0]; }
}
"""


@pytest.mark.parametrize("target", ["directx", "opengl", "slang", "vulkan"])
def test_doubles_share_their_bytes(tmp_path, target):
    def words(value):
        return struct.unpack("<2I", struct.pack("<d", value))

    number = 3.25
    out = kernel_values(
        tmp_path,
        DOUBLES,
        target,
        [("I", words(number)), ("I", (0,) * 7)],
        7,
        suffix=".cu",
    )[1]
    low, high = words(number + 1)
    assert list(out) == [
        words(number * 2)[1],
        low ^ high,
        words(number)[0] | 1,
        int(number / 2 * 8),
        words(0.5)[1],
        *_bits(1.0),
        int(number),
    ]
