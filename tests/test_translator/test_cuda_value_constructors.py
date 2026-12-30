"""``T()`` and ``T(x)`` in CUDA templates, also for types of several words, and constants that ask for a type."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

EMPTY = """
template <typename T> __device__ T zero() { return T(); }
__global__ void k(float* o, int* p) {
  int a = int(); float2 v = float2();
  o[0] = zero<float>() + a + v.x + zero<float2>().y + 1;
  p[0] = zero<unsigned char>() + int(zero<__half>()) + zero<bool>() + zero<int3>().z + 2;
}
"""
WORDS = """
template <typename T> struct Pair { T v[2]; T first() const { return T() + v[0]; } };
template <typename T> __device__ T make(const T* p, Pair<T>& b) { b.v[0] = T(p[0]); b.v[1] = T(3); return b.first() + b.v[1]; }
__global__ void k(unsigned int* o, const unsigned int* p, int* c) {
  Pair<unsigned int> b; o[0] = make<unsigned int>(p, b);
  Pair<signed char> e; signed char s = (signed char) c[1]; c[0] = make<signed char>(&s, e);
}
"""
TRAITS = """
struct A {}; struct B {};
template <typename U, typename T, int m> struct F {
  static constexpr int count = std::is_same<U, A>::value ? m * 2 : m / 2;
  T x[count];
};
template <typename U, typename T, int m> __device__ void fill(F<U, T, m>& f, int v) {
  for (int i = 0; i < F<U, T, m>::count; ++i) f.x[i] = (T) (v + i);
}
__global__ void k(int* o) {
  F<A, int, 4> p; F<B, int, 4> q;
  fill(p, 1); fill(q, 20);
  o[0] = p.x[7]; o[1] = q.x[1]; o[2] = F<B, int, 4>::count;
}
"""
SHADOWED = """
template <typename T> __device__ T twice(const T* p, int i) { return p[i] + p[i]; }
__global__ void k(const float* a, const int* b, float* o) {
  const float* p = a;
  o[0] = twice(p, 0);
  for (int i = 1; i < 3; ++i) { const int* p = b + i; o[i] = twice(p, 1); }
  o[3] = twice(p, 3);
}
"""


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_values(tmp_path, target, suffix):
    def run(source, *buffers):
        return kernel_values(tmp_path, source, target, buffers, 1, suffix=suffix)

    assert run(EMPTY, ("f", [0.0]), ("i", [0])) == [[1.0], [2]]
    first, _, second = run(WORDS, ("I", [0]), ("I", [4000000000]), ("i", [0, -7]))
    assert (first, second) == ([4000000003], [-4, -7])
    assert run(TRAITS, ("i", [0] * 3)) == [[8, 21, 2]]
    floats, ints = [0.5, 1.5, 2.5, 3.5], [1, 2, 30, 400]
    out = run(SHADOWED, ("f", floats), ("i", ints), ("f", [0.0] * 4))[2]
    assert out == [1.0, 60.0, 800.0, 7.0]


SIZES = """
#include <cuda_bf16.h>
__global__ void k(int* o) {
  o[0] = sizeof(NAME16); o[1] = sizeof(__NAME16); o[2] = sizeof(half2); o[3] = sizeof(NAME162);
}
"""


@pytest.mark.parametrize("suffix, name", [(".cu", "nv_bfloat"), (".hip", "hip_bfloat")])
@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_the_size_of_small_floats(tmp_path, target, suffix, name):
    source = SIZES.replace("NAME", name)
    out = kernel_values(tmp_path, source, target, [("i", [0] * 4)], 1, suffix=suffix)
    assert out == [[2, 2, 4, 4]]
