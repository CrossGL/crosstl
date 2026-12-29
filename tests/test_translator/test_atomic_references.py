"""Helpers that take a reference to an atomic number change the number itself, not a copy of it."""

import pytest

from tests.kernel_value_helpers import kernel_values

TARGETS = ["directx", "opengl", "vulkan", "wgsl", "slang"]
COUNT = """
#include <metal_stdlib>
using namespace metal;
uint bump(SPACE atomic_uint& n, uint by) { return atomic_fetch_add_explicit(&n, by, memory_order_relaxed); }
uint twice(SPACE atomic_uint& n, uint by) { bump(n, by); return bump(n, by); }
uint now(SPACE atomic_uint& n) { return atomic_load_explicit(&n, memory_order_relaxed); }
"""
GROUP = """
kernel void k(device uint* o [[buffer(0)]], uint i [[threadgroup_position_in_grid]]) {
  threadgroup atomic_uint n;
  threadgroup atomic_uint many[3];
  atomic_store_explicit(&n, 5, memory_order_relaxed);
  atomic_store_explicit(&many[1], 7, memory_order_relaxed);
  uint before = twice(n, i + 1);
  twice(many[1], 10);
  o[i] = before * 10000 + now(n) * 100 + now(many[1]);
}
"""
DEVICE = """
kernel void k(device atomic_uint* c [[buffer(0)]], device uint* o [[buffer(1)]],
              device atomic_uint& all [[buffer(2)]], uint i [[threadgroup_position_in_grid]]) {
  uint before = twice(c[i], i + 1);
  twice(all, 1);
  o[i] = before * 100 + now(c[i]);
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_a_reference_to_group_memory(tmp_path, target):
    source = COUNT.replace("SPACE", "threadgroup") + GROUP
    (values,) = kernel_values(tmp_path, source, target, [("I", [0] * 3)], 3)
    # Three groups with a counter each: 5, plus i + 1 twice.
    assert values == [(6 + i) * 10000 + (7 + 2 * i) * 100 + 27 for i in range(3)]


@pytest.mark.parametrize("target", TARGETS)
def test_a_reference_to_a_buffer(tmp_path, target):
    source = COUNT.replace("SPACE", "device") + DEVICE
    buffers = [("I", [10, 20, 30]), ("I", [0] * 3), ("I", [1])]
    counters, out, total = kernel_values(tmp_path, source, target, buffers, 3)
    assert counters == [12, 24, 36]
    assert out == [1112, 2224, 3336]
    assert total == [7]
