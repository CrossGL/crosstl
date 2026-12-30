"""``(N) - 1`` subtracts when ``N`` is a variable and converts ``-1`` when it is a type."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

BODY = """
  int N = 4; float W[2]; W[1] = 3.0f;
  o[0] = (float)(COUNT) + TABLE[1];
  o[1] = (int)(TABLE[0]) - N;
  o[2] = (N) - 1;
  o[3] = (int)(W[1]) - N;
  o[4] = (SIZE) * N + (COUNT) - 1;
  for (int I = 0; (I) + 1 < 4; I++) o[5] += (I) - 1;
  o[6] = less(o[6], 5);
"""
OPENCL = """
enum { COUNT = 7 };
__constant int SIZE = 3;
__constant float TABLE[3] = {0.5f, 2.0f, 4.0f};
float less(float x, int N) { return x + (N) - 1; }
__kernel void k(__global float* o) {""" + BODY + "}\n"
CUDA = (
    """
enum { COUNT = 7 };
__constant__ const int SIZE = 3;
__constant__ const float TABLE[3] = {0.5f, 2.0f, 4.0f};
template <typename T, class real, int N> __device__ T part(const float* p, T x) {
  return (T)(N) - 1 + (T)-2 + (N) - 1 + x + (T)*p + (real)-x + (real)+p[1] * 100;
}
__device__ float less(float x, int N) { return x + (N) - 1; }
__global__ void k(float* o) {"""
    + BODY
    + """
  auto before = [](int Q) { return (Q) - 1; };
  o[7] = part<float, int, 5>(o + 6, o[7] + 0.5f) + before(9);
}
"""
)


@pytest.mark.parametrize("suffix", [".cl", ".cu", ".hip"])
@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_variable_in_parentheses_is_a_value(tmp_path, target, suffix):
    options = {"suffix": suffix}
    if suffix != ".cl":
        options["source_options"] = {"threadgroup_size": [1, 1, 1]}
    source = OPENCL if suffix == ".cl" else CUDA
    values = [("f", [0, 0, 0, 0, 0, 0, 10, 20])]
    (found,) = kernel_values(tmp_path, source, target, values, 1, **options)
    last = 20 if suffix == ".cl" else 4 - 2 + 4 + 20.5 + 14 - 20 + 2000 + 8
    assert found == [9, -4, 3, -1, 18, 0, 14, last]
