"""Member functions that CUDA and HIP programs define outside their class."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

PROGRAM = """
struct P { float a; __device__ float g() const; __device__ P(float x); __device__ static int s(int i); __device__ P& operator+=(float d); };
__device__ float P::g() const { return a * 2.0f; }
__device__ P::P(float x) : a(x) {}
__device__ int P::s(int i) { return i + 1; }
__device__ P& P::operator+=(float d) { a += d; return *this; }
struct Two { __device__ float sum(float a, float b = 9.0f) const; __device__ float sum(int) const; };
__device__ inline float Two::sum(float x, float y) const { return x * 10.0f + y; }
__device__ float Two::sum(int n) const { return n * 100.0f; }
template<typename T> struct Q { T v; __device__ T twice() const; };
template<typename U> __device__ U Q<U>::twice() const { return v + v; }
__global__ void k(float* o, const float* in) { P p(in[0]); p += 4.0f; o[0] = p.g(); o[1] = P::s(3); Q<int> q; q.v = 6; o[2] = q.twice(); Two t; o[3] = t.sum(1.0f, 2.0f) + t.sum(3); }
"""


@pytest.mark.parametrize("suffix", (".cu", ".hip"))
@pytest.mark.parametrize("target", ("opengl", "vulkan", "wgsl", "directx"))
def test_values_equal_cpp(tmp_path, target, suffix):
    buffers = [("f", [0.0] * 4), ("f", [1.0])]
    values = kernel_values(tmp_path, PROGRAM, target, buffers, 1, suffix=suffix)
    assert list(values[0]) == [10.0, 4.0, 12.0, 312.0]


@pytest.mark.parametrize("suffix", (".cu", ".hip"))
def test_the_default_argument_is_the_one_of_the_declaration(tmp_path, suffix):
    path = tmp_path / f"program{suffix}"
    path.write_text("""
    struct S { float v; __device__ float scaled(float by = 4.0f) const; };
    __device__ float S::scaled(float factor) const { return v * factor; }
    __global__ void k(float* o) { S s; s.v = 2.0f; o[0] = s.scaled(); o[1] = s.scaled(3.0f); }
    """)
    output = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert "f32 factor = 4.0f" in output
    assert "S_scaled(s)" in output
    assert "S_scaled(s, 3.0f)" in output


def test_a_static_data_member_defined_outside_its_class_is_left_alone(tmp_path):
    path = tmp_path / "program.cu"
    path.write_text("""
    struct S { static const int n = 3; float v; };
    const int S::n;
    __global__ void k(float* o) { S s; s.v = 2.0f; o[0] = s.v * S::n; }
    """)
    assert "S_n" in crosstl.translate(str(path), backend="cgl", format_output=False)
