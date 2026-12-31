"""C++ features of CUDA and HIP kernels; the expected values are those of clang++."""

import pytest

from tests.kernel_value_helpers import kernel_values

# Functions that return a reference to one of their operands, and references to the result of chained calls.
REFERENCES = """struct P { float a; int b; };
struct Ch { int v; __device__ Ch& add(int a) { v += a; return *this; } __device__ Ch& mul(int a) { v *= a; return *this; } __device__ int get() const { return v; } };
__device__ float& big(float& a, float& b) { return a > b ? a : b; }
__device__ int& small(int& a, int& b) { if (a < b) return a; return b; }
__device__ P& pick(P& a, P& b, int k) { if (k == 0) { return a; } else { return b; } }
__device__ float& at(float* p, int i) { if (i < 0) return p[0]; else if (i > 3) return p[3]; return p[i]; }
template <typename T> __device__ const T& mx(const T& a, const T& b) { return a > b ? a : b; }
template <typename T> __device__ T& low(T& a, T& b) { return a < b ? a : b; }
__global__ void k(float* o) {
  float g = 2.0f, h = o[3]; big(g, h) += 1.5f; big(g, h) = big(g, h) + 1.0f; float& r = big(g, h); r *= 2.0f; o[0] = g + h * 10.0f;
  int i = 3, j = 7; small(i, j)++; small(i, j) = 9; low(i, j) -= 4; o[1] = i * 100 + j;
  P p = {1.0f, 2}, q = {3.0f, 4}; pick(p, q, 0).a = 8.0f; pick(p, q, 1).b += 5; o[2] = p.a + q.b * 10.0f + mx(p.a, q.a);
  float t[4] = {1, 2, 3, 4}; at(t, -2) += 0.5f; at(t, 9) *= 3.0f; at(t, 1) = 0.25f; o[3] = t[0] + t[1] * 2 + t[3];
  Ch c; c.v = 2; c.add(3).mul(2).add(-1); Ch& d = c.add(1); d.v++; const Ch& e = c.mul(2); o[4] = c.v + e.get() + d.get(); Ch f = c.add(1); f.v = 0; o[5] = c.v;
}
"""

# Types and values that a template takes from its parameter.
MEMBERS = """struct Holder { typedef float value_type; value_type a; enum { K = 3 }; static constexpr int N = 4; };
struct Whole { typedef int value_type; value_type a; static constexpr int N = 2; __device__ static int twice(int x) { return 2 * x; } };
template <typename H> __device__ typename H::value_type first(H h) { typename H::value_type v = h.a; return v / 2; }
template <typename H> __device__ float hold(H h) { return h.a + typename H::value_type(3.75f) + static_cast<typename H::value_type>(2.5f) + H::N; }
template <typename H> __device__ int sized(H h) { int t[H::N]; for (int i = 0; i < H::N; i++) t[i] = i; return t[H::N - 1] + int(sizeof(t)); }
template <typename H> __device__ int twice(int x) { return H::twice(x); }
__global__ void k(float* o) {
  Holder h; h.a = 5.0f; Whole w; w.a = 5;
  o[0] = first(h); o[1] = first(w); o[2] = hold(h); o[3] = hold(w); o[4] = sized(h) * 100 + sized(w); o[5] = twice<Whole>(4);
}
"""

# ``typename`` in front of a type that an expression makes.
TRAITS = """struct Yes { int v; }; struct No {};
template <bool B> struct Sel { typedef Yes type; }; template <> struct Sel<false> { typedef No type; };
template <typename T> struct Tr { typedef int type; }; template <> struct Tr<int> { using type = float; };
struct Holder { typedef float value_type; value_type a; };
__device__ float tag(float v, Yes) { return v + 6.0f; }
__device__ float tag(float v, No) { return v - 1.0f; }
template <typename T> __device__ float conv(T x) { return typename Tr<T>::type(x) + typename Tr<T>::type(0.75f); }
template <typename H> __device__ float hold(H h) { return h.a * typename H::value_type(3); }
template <int N> __device__ float pick(float v) { return tag(v, typename Sel<(N > 3)>::type()); }
template <int N> __device__ float pick2(float v) { return tag(v, typename Sel<(N > 3)>::type{}); }
__global__ void k(float* o) {
  Holder h; h.a = o[0];
  o[1] = tag(o[0], typename Sel<(5 > 3)>::type()) + tag(o[0], Sel<(1 > 3)>::type());
  o[2] = conv(3) + conv(2.75f);
  o[3] = hold(h);
  o[4] = pick<2>(1.0f); o[5] = pick<7>(1.0f) + pick2<7>(2.0f) * 10.0f;
}
"""

# A copy that a lambda captured before another lambda changed the variable.
LAMBDAS = """__global__ void k(float* o) {
  int n = int(o[1]); int k = n + 5;
  auto add = [&](float v) { k++; return v + float(k); };
  auto cp = [k](int v) { return k * v; };
  auto cq = [=](int v) { return k * v + n; };
  o[2] = add(1.0f);
  if (n > 0) { add(2.0f); }
  auto cr = [k](int v) { return k - v; };
  o[3] = float(cp(2)); o[4] = float(cq(3)); o[5] = add(0.0f) + float(cr(0));
}
"""

# ``constexpr`` functions in the values of constants and tables.
CONSTANTS = """__device__ constexpr int sq(int v) { return v * v; }
constexpr int TAB[4] = {4, 5, sq(2), 1};
constexpr int PLAIN[2] = {4, 5};
constexpr int LEN = sq(2) - 1;
constexpr float F = 0.5f * sq(3);
const int CI = sq(3) + LEN;
__constant__ const int CT[2] = {sq(1), CI};
__global__ void k(float* o) { float t[LEN]; for (int i = 0; i < LEN; i++) t[i] = TAB[i] + PLAIN[i & 1] + F + CI + CT[1]; o[0] = t[0] + t[LEN - 1]; }
"""

PROGRAMS = {
    "references": (REFERENCES, [132.0, 903.0, 106.0, 14.0, 66.0, 23.0]),
    "members": (MEMBERS, [2.5, 2.0, 15.25, 12.0, 1909.0, 8.0]),
    "traits": (TRAITS, [1.0, 7.0, 5.75, 3.0, 0.0, 87.0]),
    "lambdas": (LAMBDAS, [1.0, 2.0, 9.0, 14.0, 23.0, 19.0]),
    "constants": (CONSTANTS, [73.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
}


@pytest.mark.parametrize("target", ["opengl", "directx", "wgsl", "vulkan"])
@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("name", PROGRAMS)
def test_values(tmp_path, name, suffix, target):
    source, expected = PROGRAMS[name]
    values = kernel_values(
        tmp_path,
        source,
        target,
        [("f", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])],
        1,
        suffix=suffix,
        source_options={"threadgroup_size": [1, 1, 1]},
    )
    assert list(values[0]) == expected
