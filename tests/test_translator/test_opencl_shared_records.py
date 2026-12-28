"""OpenCL C helpers that take workgroup memory by an offset, casts of vector memory, and volatile counters."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

SORT = """
typedef struct { uint key; uint value; } Pair;
void order(__local Pair* a, __local Pair* b) {
  if (a->key > b->key) { Pair t = *a; *a = *b; *b = t; }
}
__kernel __attribute__((reqd_work_group_size(1, 1, 1)))
void sort(__global uint* values) {
  __local Pair tile[4];
  for (uint i = 0; i < 4; i++) { tile[i].key = values[i]; tile[i].value = i; }
  uint first = get_local_id(0);
  for (uint pass = 0; pass < 4; pass++)
    for (uint i = pass & 1; i + 1 < 4; i += 2)
      order(&tile[i], tile + first + i + 1);
  for (uint i = 0; i < 4; i++) values[i] = tile[i].key * 10 + tile[i].value;
}
"""
WORDS = """
__kernel __attribute__((reqd_work_group_size(1, 1, 1)))
void turn(__global uint4* seeds, __global float* out) {
  size_t i = get_global_id(0);
  uint4 seed = vload4(i, (__global uint*)seeds);
  float low = -1.5f;
  out[0] = as_float(as_uint(low) & 0x7fffffffu) + (float)seed.w;
  vstore4(seed.wzyx, i, (__global uint*)seeds);
}
"""
COUNTER = """
__kernel __attribute__((reqd_work_group_size(1, 1, 1)))
void count(volatile __global uint* total, __global uint* out) {
  out[0] = atomic_add(&total[0], 3u);
}
"""
WAIT = """
__kernel void wait_for(volatile __global uint* flag, __global uint* out) {
  while (flag[0] == 0) { }
  out[0] = flag[0];
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_helper_takes_shared_memory_from_an_offset(tmp_path, target):
    results = kernel_values(
        tmp_path, SORT, target, [("I", [7, 3, 9, 1])], 1, suffix=".cl"
    )
    assert results == [[13, 31, 70, 92]]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_vector_memory_is_read_through_its_components(tmp_path, target):
    buffers = [("I", [1, 2, 3, 4]), ("f", [0.0])]
    results = kernel_values(tmp_path, WORDS, target, buffers, 1, suffix=".cl")
    assert results == [[4, 3, 2, 1], [5.5]]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_an_atomic_counter_may_be_volatile(tmp_path, target):
    buffers = [("I", [5]), ("I", [0])]
    results = kernel_values(tmp_path, COUNTER, target, buffers, 1, suffix=".cl")
    assert results == [[8], [5]]


def test_opencl_keeps_a_volatile_buffer(tmp_path):
    path = tmp_path / "wait.cl"
    path.write_text(WAIT)
    flat = " ".join(crosstl.translate(str(path), backend="opencl").split())
    assert "volatile __global uint* flag" in flat
