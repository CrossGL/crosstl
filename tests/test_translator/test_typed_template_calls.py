"""The arithmetic of ``half`` and ``double`` in the instances of generic functions."""

import math
import re

import numpy as np
import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

VALUES = [1.0, -2.5, 0.25, -0.0625, 3.0]
SMALL = 0.044715


def _half(value):
    return float(np.float64(value).astype(np.float16))


HALVES = {
    ".cu": (
        """
#include <cuda_fp16.h>
template <typename T> __device__ T shifted(T x) { T y = x + static_cast<T>(0.044715); return y; }
template <typename T> __device__ T twice(T x) { return shifted(shifted(x)); }
template <typename T> __device__ T product(const T* p, int i) { return p[i] * static_cast<T>(0.3); }
extern "C" __global__ void k(const float* in, float* out) {
  int i = threadIdx.x + blockIdx.x * blockDim.x;
  __half h = __float2half(in[i]);
  __half pair[2] = {h, __float2half(in[i] + 1.0f)};
  out[3 * i] = __half2float(shifted(h));
  out[3 * i + 1] = __half2float(twice<__half>(h));
  out[3 * i + 2] = __half2float(product(pair, 1));
}
"""
    ),
    ".hlsl": (
        """
StructuredBuffer<float> source;
RWStructuredBuffer<float> result;
template <typename T> T shifted(T x) { T y = x + (T)0.044715; return y; }
template <typename T> T twice(T x) { return shifted(shifted(x)); }
template <typename T> T product(vector<T, 2> p) { return p.y * (T)0.3; }
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  int i = id.x;
  float16_t h = (float16_t)source[i];
  result[3 * i] = shifted(h);
  result[3 * i + 1] = twice<float16_t>(h);
  result[3 * i + 2] = product(vector<float16_t, 2>(h, (float16_t)(source[i] + 1.0f)));
}
"""
    ),
    ".slang": (
        """
StructuredBuffer<float> source;
RWStructuredBuffer<float> result;
T shifted<T : __BuiltinFloatingPointType>(T x) { T y = x + T(0.044715); return y; }
T twice<T : __BuiltinFloatingPointType>(T x) { return shifted(shifted(x)); }
T product<T : __BuiltinFloatingPointType>(vector<T, 2> p) { return p.y * T(0.3); }
[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  int i = id.x;
  half h = half(source[i]);
  result[3 * i] = float(shifted(h));
  result[3 * i + 1] = float(twice<half>(h));
  result[3 * i + 2] = float(product(half2(h, half(source[i] + 1.0f))));
}
"""
    ),
}


@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl"])
@pytest.mark.parametrize("suffix", HALVES)
def test_a_template_rounds_the_results_of_halves(tmp_path, suffix, target):
    out = kernel_values(
        tmp_path,
        HALVES[suffix],
        target,
        [("f", VALUES), ("f", [0.0] * (3 * len(VALUES)))],
        len(VALUES),
        suffix=suffix,
    )[1]
    expected = []
    for x in VALUES:
        once = _half(x + _half(SMALL))
        expected += [once, _half(once + _half(SMALL)), _half((x + 1) * _half(0.3))]
    np.testing.assert_array_equal(np.array(out), np.array(expected))


@pytest.mark.parametrize("suffix", HALVES)
def test_wgsl_rounds_them_too(tmp_path, suffix):
    path = tmp_path / f"k{suffix}"
    path.write_text(HALVES[suffix])
    code = crosstl.translate(str(path), backend="wgsl", format_output=False)
    assert re.search(r"= cgl_half_round\(\(x \+ 0\.0447082", code), code


DOUBLES = """
template <typename T> __device__ T bent(T x) { return exp(x) + static_cast<T>(0.1); }
template <typename T> __device__ T larger(T a, T b) { return a > b ? a : b; }
__device__ double larger(double a, double b) { return a > b ? a + 1.0 : b + 1.0; }
template <typename T, int N> __device__ T power(T x) { T y = x; for (int i = 1; i < N; ++i) y *= x; return sin(y); }
template <typename T> __device__ T first(const T* p) { return log(*p); }
template <> __device__ double first<double>(const double* p) { return log2(p[0]); }
template <typename T> __device__ T at(const T* p, int i) { return cos(p[i]); }
extern "C" __global__ void k(const double* in, double* out) {
  int i = threadIdx.x + blockIdx.x * blockDim.x;
  out[5 * i] = bent(in[i]);
  out[5 * i + 1] = larger(in[i], 0.5);
  out[5 * i + 2] = power<double, 3>(in[i]);
  double held[1] = {in[i] * in[i]};
  out[5 * i + 3] = first(held);
  out[5 * i + 4] = at(in, i);
}
"""


@pytest.mark.parametrize("target", ["directx", "opengl", "slang", "vulkan"])
def test_a_template_calls_the_functions_of_doubles(tmp_path, target):
    out = kernel_values(
        tmp_path,
        DOUBLES,
        target,
        [("d", VALUES), ("d", [0.0] * (5 * len(VALUES)))],
        len(VALUES),
        suffix=".cu",
    )[1]
    expected = []
    for x in VALUES:
        expected += [math.exp(x) + 0.1, max(x, 0.5) + 1.0, math.sin(x**3)]
        expected += [math.log2(x * x), math.cos(x)]
    np.testing.assert_allclose(np.array(out), np.array(expected), rtol=4e-16)


@pytest.mark.parametrize("target", ["slang", "opencl", "hip", "cuda"])
@pytest.mark.parametrize(
    "function",
    [
        "__device__ double f(double x) { return x + (double)0.1; }",
        "__device__ double f(double x) { return x + static_cast<double>(0.1); }",
        "template <typename T> __device__ T f(T x) { return x + static_cast<T>(0.1); }",
    ],
)
def test_a_literal_converted_to_double_keeps_its_digits(tmp_path, function, target):
    path = tmp_path / "k.cu"
    path.write_text(
        f'{function}\nextern "C" __global__ void k(double* out) {{ out[0] = f(out[1]); }}\n'
    )
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "0.1f" not in code
    assert ("0.1lf" if target == "slang" else "0.1") in code


@pytest.mark.parametrize(
    "target", ["vulkan", "directx", "opengl", "wgsl", "slang", "cuda", "metal", "rust"]
)
def test_a_function_that_fits_exactly_is_preferred_to_a_template(tmp_path, target):
    path = tmp_path / "k.cu"
    path.write_text("""
__device__ int pick(int a, int b);
template <typename T> __device__ T pick(T a, T b) { return a - b; }
__device__ int pick(int a, int b) { return a * 7 + b; }
extern "C" __global__ void k(const int* in, const float* x, float* out) {
  out[0] = pick(in[0], in[1]);
  out[1] = pick(x[0], x[1]);
}
""")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    if target == "vulkan":
        assert re.search(r"OpConstant %\w+ 7\n", code)
    else:
        assert re.search(r"pick_plain\(in_?\w*\[", code), code
        assert re.search(r"\* 7", code), code


NARROW = """
__device__ uint8_t larger(uint8_t a, uint8_t b) { return max(a, b); }
__device__ int larger(int a, int b) { return max(a, b) + 1; }
__device__ int16_t larger(int16_t a, int16_t b) { return a > b ? a : b; }
template <typename T> __device__ T floored(T x) { T low = 3; return larger(x, low); }
extern "C" __global__ void k(const int* in, int* out) {
  int i = threadIdx.x + blockIdx.x * blockDim.x;
  uint8_t x = in[i];
  int16_t y = in[i];
  out[6 * i] = larger(x, (uint8_t)2);
  out[6 * i + 1] = larger(x + x, 2);
  out[6 * i + 2] = floored(x);
  out[6 * i + 3] = floored(y);
  out[6 * i + 4] = floored(in[i]);
  out[6 * i + 5] = floored((int16_t)(in[i] * 2));
}
"""


@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl", "wgsl", "slang"])
def test_overloads_for_narrow_integers_are_told_apart(tmp_path, target):
    values = [0, 1, 200, 300, -5, 40000, -70000]
    out = kernel_values(
        tmp_path,
        NARROW,
        target,
        [("i", values), ("i", [0] * (6 * len(values)))],
        len(values),
        suffix=".cu",
    )[1]
    expected = []
    for value in values:
        x, y = value & 255, (value + 32768) % 65536 - 32768
        doubled = (2 * value + 32768) % 65536 - 32768
        expected += [max(x, 2), max(2 * x, 2) + 1, max(x, 3), max(y, 3)]
        expected += [max(value, 3) + 1, max(doubled, 3)]
    assert list(out) == expected


SMALL_FLOATS = """
#include <cuda_bf16.h>
#include <cuda_fp16.h>
__device__ __half same(__half x) { return x; }
__device__ __nv_bfloat16 same(__nv_bfloat16 x) { return __float2bfloat16(__bfloat162float(x) * 2.0f); }
__device__ float same(float x) { return x * 4.0f; }
extern "C" __global__ void k(const float* in, float* out) {
  int i = threadIdx.x + blockIdx.x * blockDim.x;
  __nv_bfloat16 b = __float2bfloat16(in[i]);
  __half h = __float2half(in[i]);
  out[4 * i] = __bfloat162float(same(b * b));
  out[4 * i + 1] = __bfloat162float(same(-(__nv_bfloat16(0.5f) + b)));
  out[4 * i + 2] = same(b * in[i]);
  out[4 * i + 3] = __half2float(same(h * h));
}
"""


@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl", "wgsl", "slang"])
def test_overloads_for_arithmetic_of_bfloat16_are_told_apart(tmp_path, target):
    values = [1.0, -2.5, 0.25, 3.0]
    out = kernel_values(
        tmp_path,
        SMALL_FLOATS,
        target,
        [("f", values), ("f", [0] * (4 * len(values)))],
        len(values),
        suffix=".cu",
    )[1]
    expected = []
    for x in values:
        expected += [2 * x * x, -2 * (0.5 + x), 4 * x * x, x * x]
    assert list(out) == expected
