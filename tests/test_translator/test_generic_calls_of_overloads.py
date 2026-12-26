"""A template that calls overloads which HLSL cannot tell apart, in a program whose helpers take pointers."""

import pytest

from tests.kernel_value_helpers import kernel_values

# ``unsigned`` and ``unsigned char`` are one type in HLSL, so ``biggest`` gets a name for each.
KERNEL = """__device__ unsigned biggest(unsigned a, unsigned b) { return a > b ? a : b; }
__device__ unsigned char biggest(unsigned char a, unsigned char b) { return a > b ? a : b; }
template <typename T> __device__ T at_least_seven(T x) { T seven = 7; return biggest(x, seven); }
__device__ unsigned first(const unsigned *p) { return p[0]; }
extern "C" __global__ void k(const unsigned *a, unsigned *out) {
    unsigned i = threadIdx.x + blockDim.x * blockIdx.x;
    const unsigned *from = a + i;
    out[i] = at_least_seven(first(from)) + at_least_seven((unsigned char)(first(from) + 250));
}
"""


# SPIR-V and WGSL refuse overloads with 8-bit parameters, and Rust a template that calls overloads.
@pytest.mark.parametrize("target", ("directx", "opengl", "slang"))
def test_a_template_calls_the_overload_of_its_argument(tmp_path, target):
    buffers = [("I", [3, 9, 300]), ("I", [0, 0, 0])]
    _read, written = kernel_values(tmp_path, KERNEL, target, buffers, 3, ".cu")
    assert written == [7 + 253, 9 + 7, 300 + 38]
