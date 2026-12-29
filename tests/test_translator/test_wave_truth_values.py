"""The number that a SIMD-group function returns is a truth value where a condition is expected."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

# SPIRV-Cross writes ``!!quad_broadcast((ushort)value, ...)``, because Metal broadcasts no bool.
SOURCE = """#include <metal_stdlib>
using namespace metal;
bool some(uint v) { return simd_sum(v); }
bool third(bool v) { return !!quad_broadcast((ushort)v, (ushort)2); }
kernel void k(device uint* o [[buffer(0)]], uint i [[thread_index_in_threadgroup]]) {
  uint zero = o[8];
  bool all = simd_sum(i) && simd_min(i + 1) || simd_max(zero);
  bool no = simd_sum(float(zero));
  uint found = (all ? 1 : 0) + (no ? 2 : 0) + (!simd_max(zero) ? 4 : 0) + (!simd_max(i) ? 8 : 0) + (some(i) ? 16 : 0);
  if (simd_max(i)) found += 32;
  if (simd_max(zero)) found += 64;
  found += (third((i & 3) == 2) ? 128 : 0) + (third((i & 3) == 1) ? 256 : 0);
  // The inner sum stays a number: 2 - 2 lanes would be false otherwise.
  bool nested = simd_max(simd_sum(1u) - 1u);
  while (simd_max(zero)) zero -= 1;
  o[i] = found + (nested ? 512 : 0);
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_number_is_a_condition(tmp_path, target):
    buffers = [("I", [0] * 9)]
    options = {"source_options": {"threadgroup_size": (8, 1, 1)}}
    (out,) = kernel_values(tmp_path, SOURCE, target, buffers, 1, **options)
    assert out[:8] == [1 + 4 + 16 + 32 + 128 + 512] * 8


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_vote_on_a_comparison_of_vectors(tmp_path, target):
    source = """#include <metal_stdlib>
using namespace metal;
template <typename T> bool same(T v) { return simd_all(all(v == simd_broadcast_first(v))); }
[[kernel, required_threads_per_threadgroup(8)]]
void k(device uint* o [[buffer(0)]], uint i [[thread_index_in_threadgroup]]) {
  uint3 v = uint3(1, 2, i); o[i] = (same(v) ? 1 : 0) + (same(v.xy) ? 2 : 0) + (simd_any(any(v > 9)) ? 4 : 0);
}
"""
    (out,) = kernel_values(tmp_path, source, target, [("I", [9] * 8)], 1)
    assert out == [2] * 8
