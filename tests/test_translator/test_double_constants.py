"""Constants in ``double`` arithmetic keep all their digits.

``0.1`` is a ``double`` in CUDA C++, HIP and OpenCL C, and so is ``1.0 / 3.0``. HLSL computes with literals in 64 bits
as well, and Rust gives a literal the type that its place asks for. GLSL and Slang read ``1.0 / 3.0`` as a ``float``,
which is what a GLSL program means by it, but not what a CUDA program does. The values are checked on a software driver.
"""

import math

import pytest

from tests.kernel_value_helpers import kernel_values

TARGETS = ("directx", "opengl", "vulkan", "slang")

CUDA = """extern "C" __global__ void k(const double* a, double* o, float* f) {
    unsigned int i = threadIdx.x;
    const double table[2] = {0.3, 1.0 / 7.0};
    double third = 1.0 / 3.0;
    o[0] = a[0] * 0.1;
    o[1] = third;
    o[2] = a[0] + 2.0 / 3.0;
    o[3] = table[i] + table[i + 1];
    o[4] = sqrt(2.0);
    o[5] = a[0] > 0.1 ? 0.7 : 1.0 / 9.0;
    o[6] = -(1.0 - 0.9) * a[0];
    o[7] = 0.1f;
    f[0] = 1.0 / 3.0;
}
"""
CUDA_VALUES = [
    0.1,
    1.0 / 3.0,
    1.0 + 2.0 / 3.0,
    0.3 + 1.0 / 7.0,
    math.sqrt(2.0),
    0.7,
    -(1.0 - 0.9),
    0.10000000149011612,
]

HLSL = """RWStructuredBuffer<double> a : register(u0);
RWStructuredBuffer<double> o : register(u1);
[numthreads(1, 1, 1)]
void main() {
    double third = 1.0 / 3.0;
    o[0] = a[0] * 0.1;
    o[1] = third;
    o[2] = a[0] + 2.0 / 3.0;
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_cuda_constants_are_doubles(tmp_path, target):
    buffers = [("d", [1.0]), ("d", [0.0] * 8), ("f", [0.0])]
    got = kernel_values(tmp_path, CUDA, target, buffers, 1, suffix=".cu")
    assert got[1] == pytest.approx(CUDA_VALUES, rel=1e-15)
    assert got[2] == pytest.approx([1.0 / 3.0], rel=1e-7)


@pytest.mark.parametrize("target", TARGETS)
def test_hlsl_constants_are_wide(tmp_path, target):
    buffers = [("d", [1.0]), ("d", [0.0] * 3)]
    got = kernel_values(tmp_path, HLSL, target, buffers, 1, suffix=".hlsl")
    assert got[1] == pytest.approx(CUDA_VALUES[:3], rel=1e-15)
