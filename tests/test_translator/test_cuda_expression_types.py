"""Structured bindings, and the types that template parameters take from operators, in CUDA and HIP programs.

The expected values are those that clang++ computes for the same source.
"""

import pytest

import crosstl
from crosstl.backend.import_refusals import ImportRefused
from tests.kernel_value_helpers import kernel_values

BINDINGS = """
struct Split { float whole; int part; };
__device__ Split split(float x) { Split s; s.whole = floorf(x); s.part = (int)((x - s.whole) * 100); return s; }
__global__ void k(float* o) {
  auto [w, p] = split(3.25f); o[0] = w * 100 + p;
  Split t{1.0f, 2}; auto& [a, b] = t; a += 5; b *= 3; o[1] = t.whole * 10 + t.part;
  auto [c, d] = t; c = 0; o[2] = t.whole + c + d; const auto& [e, f] = t; t.whole = 9; o[3] = e + f;
  int r[3] = {1, 2, 3}; auto [m, n, q] = r; m = 7; o[4] = r[0] * 100 + m * 10 + q;
  auto [x, y, z] = make_int3(4, 5, 6); o[5] = x * y - z; for (int i = 0; i < 2; ++i) { auto [g, h] = split(i + 0.5f); o[6 + i] = g + h; }
}
"""
DEDUCED = """
template <typename T> struct Tag { static constexpr int id = 0; }; template<> struct Tag<unsigned int> { static constexpr int id = 1; }; template<> struct Tag<unsigned long long> { static constexpr int id = 2; };
template<> struct Tag<float> { static constexpr int id = 3; }; template<> struct Tag<double> { static constexpr int id = 4; }; template<> struct Tag<int> { static constexpr int id = 5; }; template<> struct Tag<bool> { static constexpr int id = 6; };
template <typename T> __device__ int id(T x) { return Tag<T>::id; }
template <typename T> __device__ T half_of(T x) { return x / 2; }
__global__ void k(float* o) {
  float a = 3.0f; int i = 7; unsigned u = 5; o[0] = id(1u) * 10 + id(1ull); o[1] = id(a * i) * 10 + id(i * u); o[2] = id(i > 3) * 10 + id(i << 2); o[3] = id(sqrtf(a)) * 10 + id(-i);
  auto h = a * 2.0f; auto q = i + u; auto z = i * 3; o[4] = half_of(h) + half_of(z); o[5] = half_of(i) * 1.0f + half_of(a); o[6] = id(q) * 10 + id(max(i, 3)); o[7] = half_of(-7) + half_of(7u);
}
"""


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("target", ["opengl", "vulkan", "directx", "wgsl"])
@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (BINDINGS, [325, 66, 12, 15, 173, 14, 50, 51]),
        (DEDUCED, [12, 31, 65, 35, 13, 4.5, 15, 0]),
    ],
    ids=["bindings", "deduced"],
)
def test_values_equal_cpp(tmp_path, source, expected, target, suffix):
    buffers = [("f", [0.0] * 8)]
    assert (
        list(kernel_values(tmp_path, source, target, buffers, 1, suffix=suffix)[0])
        == expected
    )


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_a_binding_of_another_count_is_refused(tmp_path, suffix):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(
        "struct P { float a, b; }; __global__ void k(float* o) { P p; p.a = 1; auto [x, y, z] = p; o[0] = x; }"
    )
    with pytest.raises(ImportRefused, match="binds the names x, y, z"):
        crosstl.translate(str(path), backend="cgl", format_output=False)
