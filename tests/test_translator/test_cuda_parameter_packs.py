"""Function templates with a variable number of arguments in CUDA and HIP programs.

The expected values are those that C++ computes for the same source.
"""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

PACKS = """
template <typename... Ts> __device__ float sum(Ts... xs) { return (xs + ... + 0.0f); }
template <typename... Ts> __device__ float sum2(const Ts&... xs) { return (... + xs); }
template <typename T, typename... R> __device__ T maxv(T a, R... r) { if constexpr (sizeof...(r) == 0) return a; else { T b = maxv(r...); return a > b ? a : b; } }
__device__ float add3(float a, float b, float c) { return a + b + c; }
template <typename... Ts> __device__ float fw(Ts&&... xs) { float t[] = {xs * 2 ...}; return add3(xs...) + t[1]; }
template <typename F, typename... A> __device__ float callf(F f, A... a) { return f(a...); }
template <int... Is> __device__ int prod() { return (Is * ... * 1); }
__global__ void k(float* o) { o[0] = sum(1.0f, 2.0f, 3.5f); o[1] = maxv(2, 9, 4); o[2] = fw(1.0f, 2.0f, 3.0f); o[3] = sum2(1, 2.5f); o[4] = prod<2,3,4>(); o[5] = callf([](float a, float b) { return a - b; }, 5.0f, 3.0f); }
"""
# Folds, a recursive template, base structures, traits and references to arrays.
MIXED = """
#include <cuda_runtime.h>
enum Kind { A = 1, B = 4 };
struct Base { int id; __device__ int twice() const { return id * 2; } };
struct Derived : public Base { float w; __device__ Derived(int i, float x) : w(x) { id = i; } __device__ float mix() const { return twice() + w; } };
template <typename T> struct Traits { static constexpr bool is_int = false; using wide = double; };
template <> struct Traits<int> { static constexpr bool is_int = true; using wide = long long; };
template <typename T> __device__ int tag(T) { return Traits<T>::is_int ? 1 : 2; }
template <typename... Ts> __device__ float sum(Ts... xs) { return (xs + ... + 0.0f); }
template <typename T> __device__ T first(T a) { return a; }
template <typename T, typename... R> __device__ T maxv(T a, R... r) { if constexpr (sizeof...(r) == 0) return a; else { T b = maxv(r...); return a > b ? a : b; } }
__device__ void minmax(const int (&v)[4], int& lo, int& hi) { lo = hi = v[0]; for (int x : v) { lo = min(lo, x); hi = max(hi, x); } }
__device__ float2& operator+=(float2& a, float2 b) { a.x += b.x; a.y += b.y; return a; }
__global__ void k(float* o) {
  Derived d(3, 0.5f); o[0] = d.mix(); o[1] = tag(1) * 10 + tag(1.0f); o[2] = sum(1.0f, 2.0f, 3.5f); o[3] = maxv(2, 9, 4);
  int v[4] = {5, -2, 8, 1}, lo, hi; minmax(v, lo, hi); o[4] = lo * 10 + hi;
  const Kind kd = B; switch (kd) { case A: o[5] = 1; break; case B: o[5] = 2; break; }
  int n = 0; do { n += 3; if (n > 7) break; } while (true); o[6] = n;
  float2 q = {1, 2}; q += make_float2(1, 1) ; o[7] = q.x * q.y;
}
"""
# A return type after the parameters, member templates of constants and a union.
TYPES = """
#include <cuda_runtime.h>
#define N 4
template <typename T> struct Pair { T first; T second; };
template <typename A, typename B> __device__ auto addp(A a, B b) -> decltype(a + b) { return a + b; }
struct Mat3 { float m[3][3]; __device__ float& operator()(int r, int c) { return m[r][c]; } __device__ const float& operator()(int r, int c) const { return m[r][c]; }
  __device__ static Mat3 identity() { Mat3 r; for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) r(i, j) = i == j ? 1.f : 0.f; return r; } };
__device__ float3 operator*(const Mat3& a, float3 v) { return make_float3(a(0,0)*v.x + a(0,1)*v.y + a(0,2)*v.z, a(1,0)*v.x + a(1,1)*v.y + a(1,2)*v.z, a(2,0)*v.x + a(2,1)*v.y + a(2,2)*v.z); }
namespace util { constexpr int kSize = N * 2; template <int I> struct Fact { static constexpr int value = I * Fact<I - 1>::value; }; template <> struct Fact<0> { static constexpr int value = 1; }; }
__global__ void k(float* o) {
  Pair<float> p{1.5f, 2.5f}; o[0] = addp(p.first, 2) + p.second;
  Mat3 m = Mat3::identity(); m(0, 2) = 5; float3 r = m * make_float3(1, 2, 3); o[1] = r.x + r.y * 10;
  o[2] = util::Fact<4>::value + util::kSize;
  union { float f; unsigned u; } c; c.f = 1.0f; o[3] = c.u >> 23;
  int arr[] = {3, 1, 2}; for (int i = 0; i < 2; i++) for (int j = i + 1; j < 3; j++) if (arr[j] < arr[i]) { int t = arr[i]; arr[i] = arr[j]; arr[j] = t; } o[4] = arr[0] * 100 + arr[1] * 10 + arr[2];
  o[5] = [](int x) { return x * x; }(5);
  unsigned long long big = 0x1ffffffffull; o[6] = __popcll(big);
  o[7] = static_cast<float>(sizeof(Pair<double>)) + alignof(double);
}
"""


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("target", ["opengl", "vulkan", "directx", "wgsl"])
@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (PACKS, [6.5, 9, 10, 3.5, 24, 2]),
        (MIXED, [6.5, 12, 6.5, 9, -12, 2, 9, 6]),
        (TYPES, [6, 36, 32, 127, 123, 25, 33, 24]),
    ],
    ids=["packs", "mixed", "types"],
)
def test_values_equal_cpp(tmp_path, source, expected, target, suffix):
    if source is TYPES and target == "wgsl":
        pytest.skip("WGSL has no double")
    buffers = [("f", [0.0] * len(expected))]
    values = kernel_values(tmp_path, source, target, buffers, 1, suffix=suffix)
    assert list(values[0]) == expected


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_a_fold_goes_from_its_side(tmp_path, suffix):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(
        "template <typename... T> __device__ int left(T... x) { return (... - x); }"
        "template <typename... T> __device__ int right(T... x) { return (x - ...); }"
        "template <typename... T> __device__ bool all(T... x) { return (x && ...); }"
        "__global__ void k(int* o) { o[0] = left(1, 2, 3) + right(1, 2, 3); o[1] = all(); }"
    )
    code = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert "return ((x_0 - x_1) - x_2);" in code
    assert "return (x_0 - (x_1 - x_2));" in code
    assert "return true;" in code


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_a_fold_without_a_call_is_refused(tmp_path, suffix):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(
        "template <typename... T> __global__ void k(int* o, T... x) { o[0] = (x + ...); }"
    )
    with pytest.raises(ValueError, match="pack|template"):
        crosstl.translate(str(path), backend="opengl", format_output=False)
