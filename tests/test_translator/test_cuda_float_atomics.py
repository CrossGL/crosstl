"""Atomic operations on a buffer of ``float`` in CUDA and HIP, in the targets whose compilers give SPIR-V for them."""

import pytest

from tests.kernel_value_helpers import kernel_values

SOURCE = """
__device__ void count(float* sums, int cell) { atomicAdd(sums + cell * 2 + 1, 0.5f); }
__global__ void k(float* sums, float* o) {
  int i = blockIdx.x;
  atomicAdd(&sums[0], 1.5f);
  count(sums, i & 1);
  if (i == 0) o[0] = atomicExch(&o[1], 4.0f);
  if (i == 1) o[2] = atomicAdd(o + 2 + i, 0.25f);
}
"""


@pytest.mark.parametrize("target", ["vulkan", "opengl", "wgsl", "slang"])
@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_every_thread_adds_to_a_float(tmp_path, suffix, target):
    buffers = [("f", [1.0, 0.0, 0.0, 0.0]), ("f", [0.0, 7.0, 0.0, 3.0])]
    sums, values = kernel_values(tmp_path, SOURCE, target, buffers, 4, suffix=suffix)
    assert sums == [7, 1, 0, 1]
    assert values == [7, 4, 3, 3.25]
