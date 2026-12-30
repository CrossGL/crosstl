"""A structure that a helper function keeps in shared memory is one object for the block, also behind pointers."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

SOURCE = """
struct Slots { int values[8]; int count; };
__device__ void put(Slots* s, int v) { s->values[threadIdx.x] = v; }
__device__ int mirrored(int v, int scale) {
  __shared__ Slots slots;
  if (threadIdx.x == 0) slots.count = 0;
  __syncthreads();
  put(&slots, v * scale);
  atomicAdd(&slots.count, 1);
  __syncthreads();
  return slots.values[7 - threadIdx.x] * 100 + slots.count;
}
__global__ void k(const int* x, int* y) {
  y[threadIdx.x] = mirrored(x[threadIdx.x], 2);
  __syncthreads();
  y[threadIdx.x + 8] = mirrored(x[threadIdx.x], 3);
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_threads_share_the_record_of_a_helper(tmp_path, target):
    x = [3, 1, 4, 1, 5, 9, 2, 6]
    buffers = [("i", x), ("i", [0] * 16)]
    options = {"source_options": {"threadgroup_size": [8, 1, 1]}}
    _, y = kernel_values(tmp_path, SOURCE, target, buffers, 1, ".cu", **options)
    assert y == [scale * 100 * v + 8 for scale in (2, 3) for v in reversed(x)]
