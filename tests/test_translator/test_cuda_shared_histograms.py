"""CUDA helpers that count in shared memory, and loops over the elements of a constant array."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
from tests.test_translator.test_codegen.opencl_check import translate

HISTOGRAM = """
inline __device__ void add_word(unsigned *bins, unsigned data) {
    bins[(unsigned(data) >> 0) & 3u]++;
    atomicAdd(bins + ((data >> 8) & 3u), 1);
    atomicAdd(&bins[(data >> 16) & 3u], 1U);
}
__global__ void k(unsigned *o) {
    __shared__ unsigned bins[8];
    for (int i = 0; i < 8; i++) bins[i] = 0;
    __syncthreads();
    add_word(bins, 0x20100);
    add_word(bins, 0x30303);
    add_word(o, 0x10203);
    __syncthreads();
    o[4] = bins[0] + bins[1] * 10 + bins[2] * 100 + bins[7] * 1000;
    o[5] = bins[3];
}
"""
CONSTANT_LOOP = """
__constant__ int2 offsets[3] = {{1, 2}, {3, 4}, {5, 6}};
__global__ void k(float *o) { for (const auto &x : offsets) { o[0] += x.x; o[1] += x.y; } }
"""


@pytest.mark.parametrize("target", ("opengl", "directx", "vulkan", "wgsl"))
def test_shared_histograms_count_as_in_cuda(tmp_path, target):
    written = kernel_values(
        tmp_path, HISTOGRAM, target, [("I", [0] * 6)], 1, suffix=".cu"
    )
    assert list(written[0]) == [0, 1, 1, 1, 111, 3]


def test_opencl_atomics_name_the_memory_of_a_pointer_parameter(tmp_path):
    code = translate(tmp_path, HISTOGRAM, "histogram.cu")
    assert "__local uint* bins" in code and "__global uint* bins" in code


def test_wgsl_loops_over_a_constant_array(tmp_path):
    path = tmp_path / "loop.cu"
    path.write_text(CONSTANT_LOOP)
    code = crosstl.translate(str(path), backend="wgsl", format_output=False)
    assert "i32(3)" in code
