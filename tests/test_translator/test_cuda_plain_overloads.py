"""Which of a function and a template of the same name a call takes ([over.match.best]p2)."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

# A plain function adds 1000 or 100, its template does not.
SOURCE = """
__device__ int num(float a, unsigned b) { return 100 + (int) b; }
template <typename T> __device__ int num(T a, unsigned b) { return (int) b; }
__device__ int small(__half a, unsigned b) { return 100 + (int) b; }
template <typename T> __device__ int small(T a, unsigned b) { return (int) b; }
__device__ int len(const float* a, int n) { return 1000 + n; }
template <typename T> __device__ int len(const T* a, int n) { return n; }
__device__ int put(const float* a, int n) { return 1000 + n; }
template <typename T> __device__ int put(T* a, int n) { return n; }
__device__ int far(float* a, unsigned n) { return 1000 + n; }
template <typename T> __device__ int far(T* a, unsigned n) { return n; }
__device__ int two(float a, float b) { return 101; }
template <typename T> __device__ int two(T a, T b) { return 2; }
extern "C" __global__ void k(int* o, float* f, const float* g, const int* h) {
  float local[3] = {1, 2, 3};
  signed char c = h[0];
  __half s = __float2half(f[0]);
  o[0] = num(f[0], 7); o[1] = num(h[0], 5); o[2] = num(f[0], 7u); o[3] = num(f[0], h[0]); o[4] = num(c, 9);
  o[5] = small(s, 5); o[6] = small(f[0], 5); o[7] = small(c, 5);
  o[8] = len(f, 4); o[9] = len(g, 4); o[10] = len(h, 4); o[11] = len(local, 7); o[12] = len(g + 1, 8);
  o[13] = put(f, 5); o[14] = put(g, 5); o[15] = put(local, 7);
  o[16] = far(f, 6);
  o[17] = two(f[0], f[1]); o[18] = two(h[0], h[1]); o[19] = two(f[0], h[1]);
}
"""

# What g++ gives, with ``short`` in place of ``__half``.
EXPECTED = [
    *(107, 5, 107, 103, 9),
    *(105, 5, 5),
    *(1004, 1004, 4, 1007, 1008),
    *(5, 1005, 7),
    1006,
    *(101, 2, 101),
]


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_a_function_is_preferred_to_an_equal_template(tmp_path, suffix, target):
    buffers = [("i", [0] * 20), ("f", [2.0] * 4), ("f", [2.0] * 4), ("i", [3, 4])]
    out = kernel_values(tmp_path, SOURCE, target, buffers, 1, suffix=suffix)[0]
    assert out == EXPECTED


GENERIC = """
shader overloads {
  RWStructuredBuffer<int> o @binding(0);
  RWStructuredBuffer<float> f @binding(1);
  int num(float a, uint b) { return 100 + int(b); }
  generic<T> int num(T a, uint b) { return int(b); }
  compute {
    layout(local_size_x = 1) in;
    void main() { o[0] = num(f[0], 7); o[1] = num(int(f[0]), 7); o[2] = num(f[0], 7u); }
  }
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_literal_that_converts_alike_does_not_choose_the_generic(tmp_path, target):
    buffers = [("i", [0] * 3), ("f", [2.0])]
    out = kernel_values(tmp_path, GENERIC, target, buffers, 1, suffix=".cgl")[0]
    assert out == [107, 7, 107]
