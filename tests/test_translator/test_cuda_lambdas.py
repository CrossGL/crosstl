"""Lambdas, ``auto`` results and ``decltype`` in the device code of CUDA and HIP programs.

The expected values are those that clang++ computes for the same source.
"""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

CALLED = """
template <typename F> __device__ float integrate(F f, float a, float b, int n) { float h = (b - a) / n, s = 0; for (int i = 0; i < n; ++i) s += f(a + (i + 0.5f) * h); return s * h; }
struct Sq { float k; __device__ float operator()(float x) const { return k * x * x; } };
__global__ void k(float* o) {
  float w = 2.0f; o[0] = integrate([=](float x) { return w * x; }, 0.0f, 1.0f, 8);
  auto add = [](float a, float b) { return a + b; }; o[1] = add(1.0f, 2.0f);
  int c = 0; auto inc = [&](int d) { c += d; return c; }; inc(3); inc(4); o[2] = c;
  o[3] = integrate(Sq{3.0f}, 0.0f, 1.0f, 4);
  auto gen = [](auto x) { return x * 2; }; o[4] = gen(4) + gen(1.5f);
  auto rec = [&]() { for (int i = 0; i < 4; ++i) { if (i == 2) return i * 10; } return -1; }; o[5] = rec();
}
"""
GIVEN = """
template <typename F, typename T> __device__ void each(T* d, int n, F&& f) { for (int i = 0; i < n; ++i) f(d[i], i); }
template <typename F> __device__ float twice(const F& f, float x) { return f(f(x)); }
template <typename F, typename G> __device__ auto compose(F f, G g, float x) { return g(f(x)); }
template <typename T> __device__ T sum_with(const T* in, int n, T init) { auto op = [](const T& a, const T& b) { return a + b; }; T s = init; for (int i = 0; i < n; ++i) s = op(s, in[i]); return s; }
struct P { float x, y; };
__device__ auto square(float x) { return x * x; }
__global__ void k(float* o) {
  float t[4] = {1, 2, 3, 4}; float acc = 0; each(t, 4, [&](float& v, int i) { v *= 2; acc += v * i; }); o[0] = acc;
  float w = 3; auto scale = [w](float x) { return x * w; }; w = 100; o[1] = twice(scale, 2.0f); o[2] = compose(scale, [&](float x) { return x + w; }, 1.0f);
  o[3] = sum_with(t, 4, 0.5f); P p{1, 2}; auto len = [&]() -> float { return p.x * 10 + p.y; }; p.y = 7; o[4] = len();
  auto set = [=](int i, float v) { o[i] = v; }; set(5, square(4)); auto clampf = [lo = 0.25f, hi = w * 0.01f](float v) { if (v < lo) return lo; return v > hi ? hi : v; }; o[6] = clampf(-1) + clampf(9);
  const int n = 3; auto tri = [&](auto x) { decltype(x) r = 0; for (int i = 0; i <= n; ++i) r += x * i; return r; }; o[7] = tri(2) + tri(0.5f) + [](int q) { return q * 100; }(1);
}
"""
DECLTYPE = """
template<typename T> __device__ T f(T x){ decltype(x) r = 0; decltype(x*2.0f) q = 1; r += x; return r; } __global__ void k(float*o){ o[0]=f(1.5f); }
"""


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("target", ["opengl", "vulkan", "directx", "wgsl"])
@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (CALLED, [1, 3, 7, 0.984375, 11, 20]),
        (GIVEN, [40, 18, 103, 20.5, 17, 16, 1.25, 115]),
        (DECLTYPE, [1.5]),
    ],
    ids=["called", "given", "decltype"],
)
def test_values_equal_cpp(tmp_path, source, expected, target, suffix):
    buffers = [("f", [0.0] * len(expected))]
    values = kernel_values(tmp_path, source, target, buffers, 1, suffix=suffix)
    assert list(values[0]) == expected


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_captures_become_parameters(tmp_path, suffix):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(
        "__global__ void k(float* o) { int n = 1; float w = o[1]; auto f = [&n, w](float x) { n++; return x * w; }; "
        "w = 3; o[0] = f(2.0f) + n; }"
    )
    code = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert "f32 k_f(f32 x, inout i32 n, f32 w)" in code
    assert "lambda" not in code
    # The closure keeps the value that ``w`` had when it was made.
    assert "k_f(2.0f, n, k_f_w)" in code
