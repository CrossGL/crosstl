"""Range loops, ``begin``/``end`` and pointers into the arrays of structures in CUDA and HIP programs.

The expected values are those that C++ computes for the same source.
"""

import pytest

from tests.kernel_value_helpers import kernel_values

# ``x`` names the element in the first loop, and is a copy of it in the second one.
WRITTEN = """
struct S { float d[4]; };
__global__ void k(float* o) {
  S a; for (int i = 0; i < 4; i++) a.d[i] = i * i;
  for (auto& x : a.d) x += 1; o[0] = a.d[3]; for (float x : a.d) o[1] += x;
}
"""
CONTAINER = """
template <typename T, int N> struct Array { T d[N]; __device__ T* begin() { return d; } __device__ T* end() { return d + N; } __device__ constexpr int size() const { return N; } __device__ T& operator[](int i) { return d[i]; } __device__ T* data() { return d; } };
__device__ float total(const float* p, int n) { float s = 0; for (int i = 0; i < n; i++) s += p[i]; return s; }
__global__ void k(float* o) {
  Array<float, 4> a; for (int i = 0; i < a.size(); i++) a[i] = i * i; float s = 0; for (float* q = a.begin(); q != a.end(); ++q) s += *q; o[0] = s;
  for (auto& x : a) x += 1; o[1] = a[3]; o[2] = total(a.data(), 4); o[3] = total(a.d, 2); float* z = a.d + 1; *z = 50; z[1] = 60; o[4] = a[1] + a[2]; o[5] = z - a.d; for (float x : a.d) o[6] += x;
}
"""
SPAN = """
template <typename T> struct Span { T* p; int n; __device__ Span(T* q, int c) : p(q), n(c) {} __device__ T* begin() const { return p; } __device__ T* end() const { return p + n; } __device__ int size() const { return n; } __device__ T& operator[](int i) const { return p[i]; } };
__global__ void k(float* o) {
  Span<float> s(o, 4); for (auto& x : s) { x += 2; } s[1] = 7; float t = 0; for (float x : s) { if (x == 7) continue; t += x; } o[5] = t; o[6] = s.size(); float* q = s.begin() + 2; *q = 8;
}
"""
WALKED = """
struct S { float d[4]; };
__global__ void k(float* o) { S a; for (int i = 0; i < 4; i++) a.d[i] = i + 1; float s = 0; for (float* q = a.d; q != a.d + 4; ++q) s += *q; o[0] = s; }
"""
STEPPED = """
struct S { float d[4]; };
__global__ void k(float* o) { S a; for (int i = 0; i < 4; i++) a.d[i] = i + 1; float* z = a.d + 1; *z = 50; z[1] = 60; o[0] = a.d[1]; o[1] = a.d[2]; o[2] = z - a.d; }
"""
ADDRESSED = """
struct S { float d[4]; };
__global__ void k(float* o) { S a; for (int i = 0; i < 4; i++) a.d[i] = i + 1; float* z = &a.d[0] + 1; *z = 50; z[1] = 60; o[0] = a.d[1]; o[1] = a.d[2]; o[2] = z - &a.d[0]; }
"""


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("target", ["opengl", "vulkan", "directx", "wgsl"])
@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (WRITTEN, [10, 18]),
        (CONTAINER, [14, 10, 18, 3, 110, 1, 121]),
        (SPAN, [2, 7, 8, 2, 0, 6, 4]),
        (WALKED, [10]),
        (STEPPED, [50, 60, 1]),
        (ADDRESSED, [50, 60, 1]),
    ],
    ids=["written", "container", "span", "walked", "stepped", "addressed"],
)
def test_values_equal_cpp(tmp_path, source, expected, target, suffix):
    buffers = [("f", [0.0] * len(expected))]
    values = kernel_values(tmp_path, source, target, buffers, 1, suffix=suffix)
    assert list(values[0]) == expected
