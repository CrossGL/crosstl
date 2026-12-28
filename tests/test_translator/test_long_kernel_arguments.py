"""64-bit integers among the by-value arguments of CUDA and HIP kernels, which become a constant block."""

import struct

import pytest

from tests.kernel_value_helpers import kernel_values

LATTICE = """
__global__ void k(long long* o, long long rows, int step, unsigned long long limit) {
  long long i = (long long)blockIdx.x * step;
  o[blockIdx.x] = i % rows + (long long)(limit >> 32);
}
"""


@pytest.mark.parametrize("target", ["vulkan", "directx", "slang", "rust"])
def test_a_cuda_kernel_takes_them_by_value(tmp_path, target):
    arguments = struct.pack("<qiiQq", 5, 3, 0, 7 << 32, 0)
    buffers = [("q", [0] * 4), ("B", list(arguments))]
    values, _ = kernel_values(tmp_path, LATTICE, target, buffers, 4, suffix=".cu")
    assert values == [7, 10, 8, 11]


@pytest.mark.parametrize("target", ["vulkan", "opengl", "slang", "rust"])
def test_a_hip_kernel_takes_them_by_value(tmp_path, target):
    # Each argument has a constant block of its own.
    buffers = [("q", [0] * 4), ("q", [5, 0]), ("i", [3, 0, 0, 0]), ("Q", [7 << 32, 0])]
    values, *_ = kernel_values(tmp_path, LATTICE, target, buffers, 4, suffix=".hip")
    assert values == [7, 10, 8, 11]
