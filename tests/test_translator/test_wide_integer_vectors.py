"""Vectors of 64-bit integers in WGSL output: structures of pairs of 32-bit words."""

from __future__ import annotations

import pytest

from tests.test_translator.test_memory_views import _results

KERNEL = """#include <metal_stdlib>
using namespace metal;
kernel void run(device ulong4* x [[buffer(0)]], device long3* s [[buffer(1)]], device uint* o [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  ulong4 a = x[0], b = x[1];
  x[2] = a * b + ulong4(7);
  x[3] = (a ^ b) >> 5;
  long3 p = s[0];
  p.y -= 4;
  p = -p * long3(1, -2, 3);
  s[1] = p / 3;
  uint4 low = uint4(a) ^ uint4(b >> 32);
  o[0] = low.x + low.w;
  bool4 less = a < b;
  o[1] = uint(less.x) + 2 * uint(less.y) + 4 * uint(any(a == b));
  ulong4 m = max(a, b);
  o[2] = uint(m.z >> 32);
  ulong2 two = m.wx;
  x[0] = i == 0 ? ulong4(two, a.yz) : b;
  o[3] = uint(float3(p).z * -1.0f);
  s[2] = select(p, long3(9), p > 0);
  ulong4 mixed = ulong4(uint4(1, 2, 3, 4)) << 40;
  o[4] = uint(mixed[i + 2] >> 38);
}
"""
MASK = (1 << 64) - 1
A = [3, 0xFFFFFFFFFFFFFFFF, 0x123456789ABCDEF0, 1 << 40]
B = [5, 2, 0x0FEDCBA987654321, 1 << 40]
P = [-10, 1 << 35, 7]


def _words(values):
    return [
        word for v in values for word in ((v & MASK) & 0xFFFFFFFF, (v & MASK) >> 32)
    ]


def _divided(value, by):
    return abs(value) // by * (1 if value >= 0 else -1)


@pytest.mark.parametrize("target", ["vulkan", "wgsl"])
def test_operations_work_lane_by_lane(tmp_path, target):
    unused = [0] * 8
    x, s, o = _results(
        tmp_path,
        target,
        KERNEL,
        ".metal",
        [
            _words(A) + _words(B) + unused * 2,
            _words(P) + [0] * 18,
            [0] * 5,
        ],
    )
    low = [(a ^ (b >> 32)) & 0xFFFFFFFF for a, b in zip(A, B)]
    most = [max(a, b) for a, b in zip(A, B)]
    p = [-v * k for v, k in zip([P[0], P[1] - 4, P[2]], (1, -2, 3))]
    assert x == [
        *_words([most[3], most[0], A[1], A[2]]),
        *_words(B),
        *_words([a * b + 7 for a, b in zip(A, B)]),
        *_words([(a ^ b) >> 5 for a, b in zip(A, B)]),
    ]
    assert s[8:14] == _words([_divided(v, 3) for v in p])
    assert s[16:22] == _words([9 if v > 0 else v for v in p])
    assert o == [
        (low[0] + low[3]) & 0xFFFFFFFF,
        1 + 2 * 0 + 4,
        most[2] >> 32,
        21,
        (3 << 40) >> 38,
    ]


MEMBERS = """#include <metal_stdlib>
using namespace metal;
struct S { uint a; ulong2 b; ushort c; long3 d; ulong e; };
void bump(thread S& s, ulong2 by) { s.b += by; s.d.z -= 1; }
kernel void run(device S* s [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  S t = s[1];
  bump(t, ulong2(1, 1ul << 33));
  t.e = t.b.y + t.a;
  s[0] = t;
  s[0].d.xy = t.d.zx * 2;
}
"""


@pytest.mark.parametrize("target", ["vulkan", "wgsl"])
def test_a_vector_member_of_a_structure_keeps_its_place(tmp_path, target):
    """``S`` takes 128 bytes: ``a`` at 0, ``b`` at 16, ``c`` at 32, ``d`` at 64 and ``e`` at 96."""

    def record(a, b, d, e):
        words = [a, 0, 0, 0, *_words(b), 0, 0, 0, 0, 0, 0, 0, 0]
        return words + _words(d) + [0, 0] + _words([e]) + [0] * 6

    second = record(5, [(1 << 32) - 1, 3], [-1, 1 << 40, 0], 9)
    (found,) = _results(tmp_path, target, MEMBERS, ".metal", [[0] * 32 + second])
    b = [1 << 32, 3 + (1 << 33)]
    assert found == record(5, b, [-2, -2, -1], b[1] + 5) + second
