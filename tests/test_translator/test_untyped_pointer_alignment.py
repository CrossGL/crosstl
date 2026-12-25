"""A helper that tells the alignment of pointers to any type, as candle's ``is_aligned_16(const void *ptr)``."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

CUDA = """#include <stdint.h>
__device__ __forceinline__ bool is_aligned_16(const void *ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) % 16) == 0;
}
extern "C" __global__ void k(const float *a, const short *b, unsigned *out) {
    unsigned i = threadIdx.x + blockDim.x * blockIdx.x;
    unsigned found = is_aligned_16(a + i) ? 1 : 0;
    found += is_aligned_16(b + i) ? 2 : 0;
    found += is_aligned_16(out + 2 * i) ? 4 : 0;
    out[i] = found;
}
"""
METAL = """#include <metal_stdlib>
using namespace metal;
inline bool is_aligned_16(const device void *ptr) { return (reinterpret_cast<ulong>(ptr) % 16) == 0; }
kernel void k(const device float *a [[buffer(0)]], const device short *b [[buffer(1)]],
              device uint *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint found = is_aligned_16(a + i) ? 1 : 0;
    found += is_aligned_16(b + i) ? 2 : 0;
    found += is_aligned_16(out + 2 * i) ? 4 : 0;
    out[i] = found;
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("source, suffix", [(CUDA, ".cu"), (METAL, ".metal")])
def test_the_alignment_of_pointers_to_several_types(tmp_path, target, source, suffix):
    buffers = [("f", [0.0] * 9), ("I", [0] * 9), ("I", [9] * 18)]
    *_read, found = kernel_values(tmp_path, source, target, buffers, 9, suffix)
    assert found[:9] == [7, 0, 4, 0, 5, 0, 4, 0, 7]
