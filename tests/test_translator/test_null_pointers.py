"""Pointers that are always null, which a template passes for an argument it does not use."""

from __future__ import annotations

import pytest

from tests.test_translator.test_memory_views import TARGETS, _results

KERNEL = """#include <metal_stdlib>
using namespace metal;

static void take(const thread uint* values, const thread int* ids, thread uint* v, thread int* w, int i) {
  v[i] = values[i];
  w[i] = ids[i];
}

template <bool ARG>
void sort(thread uint* values, thread int* ids, int n) {
  thread uint v[4];
  thread int w[4];
  for (int i = 0; i < 4; ++i) { if (ARG) ids[i] = 10 * i; }
  const thread uint* a = values + n;
  const thread int* b = ARG ? ids + n : nullptr;
  a += 1;
  b += 1;
  take(a, b, v, w, 1);
  values[0] = v[1];
  if (ARG) { ids[0] = w[1]; }
}

kernel void run(device uint* o [[buffer(0)]], uint l [[thread_position_in_grid]]) {
  uint values[64 == 0 ? 1 : 64];
  int ids[8];
  for (int i = 0; i < 8; ++i) { values[i] = o[i]; ids[i] = 0; }
  sort<true>(values, ids, 1);
  o[0] = values[0];
  o[1] = uint(ids[0]);
  sort<false>(values, 64 == 0 ? ids : nullptr, 2);
  o[2] = values[0];
  o[3] = uint(ids[0]);
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_an_unused_argument_is_null(tmp_path, target):
    (values,) = _results(
        tmp_path, target, KERNEL, ".metal", [[5, 6, 7, 8, 9, 10, 11, 12]]
    )
    assert values[:4] == [8, 30, 9, 30]


@pytest.mark.parametrize("target", TARGETS)
def test_a_write_through_a_null_pointer_changes_nothing(tmp_path, target):
    """C leaves it undefined. Reads through such a pointer give zero, and other variables keep their values."""
    source = """#include <metal_stdlib>
using namespace metal;
void put(thread uint* values, thread int* ids, int i) { values[i] = 1; ids[i] = i + 7; }
kernel void run(device uint* o [[buffer(0)]], uint l [[thread_position_in_grid]]) {
  uint values[4] = {2, 3, 4, 5}; put(values, nullptr, 0); o[l] = values[0]; o[l + 1] = values[1];
}"""
    assert _results(tmp_path, target, source, ".metal", [[0, 0]]) == [[1, 3]]
