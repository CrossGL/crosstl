"""Calls that give two references parts of one variable, which WGSL allows for no two pointers."""

from __future__ import annotations

import pytest

from tests.test_translator.test_memory_views import _results

KERNEL = """#include <metal_stdlib>
using namespace metal;
struct P { uint x; uint y[2]; };
static void exchange(thread uint& a, thread uint& b) { uint w = a; a = b; b = w; }
static void bump(thread uint& a, thread uint& b) { a += 1; b += a; }
static void pass_on(thread uint& a, thread uint& b) { bump(a, b); a += 100; }
static void part(thread P& p, thread uint& x) { x += 1; p.y[1] = p.x; }
kernel void run(device uint* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  uint v[4];
  for (int j = 0; j < 4; ++j) v[j] = o[j];
  for (int j = 0; j < 3; ++j) { if (v[j + 1] < v[j]) exchange(v[j], v[j + 1]); }
  uint z = 5;
  exchange(z, v[0]);
  bump(v[1], v[i + 1]);
  pass_on(z, z);
  P p;
  p.x = 3;
  part(p, p.x);
  for (int j = 0; j < 4; ++j) o[j] = v[j];
  o[4] = z;
  o[5] = p.x;
  o[6] = p.y[1];
}
"""


@pytest.mark.parametrize("target", ["vulkan", "wgsl"])
def test_references_to_one_variable(tmp_path, target):
    words = [9, 7, 3, 8, 0, 0, 0, 0]
    (words,) = _results(tmp_path, target, KERNEL, ".metal", [words])
    # One pass of a bubble sort gives 7, 3, 8, 9.
    assert words == [5, 8, 8, 9, 2 * (7 + 1) + 100, 4, 4, 0]
