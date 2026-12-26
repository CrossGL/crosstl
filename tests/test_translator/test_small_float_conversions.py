"""A ``double`` becomes a ``half`` or a ``bfloat16`` with one rounding, in every target that writes it through floats."""

import numpy as np
import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

TARGETS = ("vulkan", "directx", "opengl")

CUDA = """
struct Pair { __half first; float second; };
__device__ __half narrow(double x) { return x; }
__device__ float widen(__half x) { return x; }
extern "C" __global__ void convert(const double* in, float* out) {
  int i = threadIdx.x + blockIdx.x * blockDim.x;
  double x = in[i];
  __half assigned = in[i];
  __half sum = (__half)0.25;
  sum = sum + x;
  Pair pair = {x, 1.0f};
  out[8 * i] = (__half)x;
  out[8 * i + 1] = assigned;
  out[8 * i + 2] = sum;
  out[8 * i + 3] = pair.first;
  out[8 * i + 4] = narrow(x);
  out[8 * i + 5] = widen(x);
  out[8 * i + 6] = (__half)(x * 3.0);
  out[8 * i + 7] = (__half)1.00048828125000000001;
}
"""
VALUES = [
    1.0,
    -0.0,
    1 + 2**-11,  # Between two halves.
    1 + 2**-11 + 2**-40,  # Just above: a float in between would lose the difference.
    1 + 2**-11 - 2**-40,
    1 + 3 * 2**-11,
    1 + 3 * 2**-11 - 2**-45,
    -(2049 + 2**-30),
    65519.999999999,
    65520.0,
    1e300,
    -1e39,
    2**-24 * 0.5,
    2**-24 * 0.5 + 2**-70,
    2**-24 * 1.5,
    2**-24 * 1.5 - 2**-60,
    1e-310,
    2**-126 - 2**-160,
    float("inf"),
    float("-inf"),
    np.pi,
    -np.e * 1e-6,
    0.1,
    3.0e-5,
]


def _half(value):
    with np.errstate(all="ignore"):
        return float(np.float64(value).astype(np.float16))


@pytest.mark.parametrize("target", TARGETS)
def test_a_double_is_rounded_to_a_half_once(tmp_path, target):
    out = kernel_values(
        tmp_path,
        CUDA,
        target,
        [("d", VALUES), ("f", [0.0] * (8 * len(VALUES)))],
        len(VALUES),
        suffix=".cu",
    )[1]
    expected = []
    for x in VALUES:
        once = _half(x)
        expected += [once, once, _half(0.25 + x), once, once, once, _half(x * 3.0)]
        expected.append(_half(1.00048828125000000001))
    np.testing.assert_array_equal(np.array(out), np.array(expected))
    assert np.array_equal(np.signbit(out), np.signbit(expected))


HLSL = """
StructuredBuffer<double> source;
RWStructuredBuffer<float> result;
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  double2 pair = double2(source[id.x], -source[id.x]);
  float16_t2 both = float16_t2(pair);
  float16_t3 mixed = float16_t3(source[id.x], 0.5, both.y);
  mixed.y += source[id.x];
  result[4 * id.x] = both.x;
  result[4 * id.x + 1] = mixed.z;
  result[4 * id.x + 2] = mixed.x;
  result[4 * id.x + 3] = mixed.y;
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_vectors_of_doubles_are_rounded_once(tmp_path, target):
    out = kernel_values(
        tmp_path,
        HLSL,
        target,
        [("d", VALUES), ("f", [0.0] * (4 * len(VALUES)))],
        len(VALUES),
        suffix=".hlsl",
    )[1]
    expected = [
        value
        for x in VALUES
        for value in (_half(x), _half(-x), _half(x), _half(x + 0.5))
    ]
    np.testing.assert_array_equal(np.array(out), np.array(expected))


def _bfloat(value):
    """``value`` as a bfloat16, with ties to even."""
    if not np.isfinite(value) or value == 0:
        return value
    step = 2.0 ** (max(np.frexp(value)[1] - 1, -126) - 7)
    rounded = float(np.rint(value / step) * step)
    return rounded if abs(rounded) < 2.0**128 else float(np.copysign(np.inf, value))


@pytest.mark.parametrize("target", TARGETS)
def test_a_double_is_rounded_to_a_bfloat16_once(tmp_path, target):
    source = """
extern "C" __global__ void convert(const double* in, float* out) {
  int i = threadIdx.x + blockIdx.x * blockDim.x;
  __nv_bfloat16 assigned = __nv_bfloat16(in[i]);
  out[i] = __bfloat162float(assigned);
}
"""
    values = [
        1.0,
        1 + 2**-8,
        1 + 2**-8 + 2**-40,
        1 + 3 * 2**-8 - 2**-45,
        -(257 + 2**-30),
        3.4e38,
        1e300,
        0.1,
        -np.pi * 1e20,
        2**-120 * (1 + 2**-8 + 2**-50),
    ]
    out = kernel_values(
        tmp_path,
        source,
        target,
        [("d", values), ("f", [0.0] * len(values))],
        len(values),
        suffix=".cu",
    )[1]
    np.testing.assert_array_equal(np.array(out), np.array([_bfloat(x) for x in values]))


@pytest.mark.parametrize("target", ["directx", "opengl"])
def test_a_program_constant_holds_its_rounded_value(tmp_path, target):
    path = tmp_path / "constant.hlsl"
    path.write_text(
        "static const float16_t third = 0.33333333333333333L;\n"
        "RWStructuredBuffer<float> result;\n"
        "[numthreads(1, 1, 1)] void main() { result[0] = third; }\n"
    )
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "odd_float" not in code
    assert str(_half(1 / 3)) in code


LISTS = {
    ".cu": (
        """
struct Pair { __half first; float second; };
extern "C" __global__ void convert(const float* in, float* out) {
  float x = in[0];
  Pair pair = {x, 1.0f};
  Pair other;
  other = {x, 2.0f};
  __half row[2] = {x, 0.1f};
  out[0] = pair.first; out[1] = other.first; out[2] = row[0]; out[3] = row[1];
}
"""
    ),
    ".hlsl": (
        """
struct Pair { float16_t first; float second; };
struct Two { Pair a; float16_t2 b; };
StructuredBuffer<float> source;
RWStructuredBuffer<float> result;
[numthreads(1, 1, 1)]
void main() {
  float x = source[0];
  Two two = {{x, 1.0}, {x, x}};
  float16_t2 rows[2] = {{x, 0.0}, {x, 0.1}};
  result[0] = two.a.first; result[1] = two.b.y; result[2] = rows[1].x; result[3] = rows[1].y;
}
"""
    ),
}


@pytest.mark.parametrize("target", (*TARGETS, "wgsl"))
@pytest.mark.parametrize("suffix", LISTS)
def test_the_floats_of_a_brace_list_are_rounded(tmp_path, suffix, target):
    buffers = [("f", [1 + 2**-11]), ("f", [0.0] * 4)]
    out = kernel_values(tmp_path, LISTS[suffix], target, buffers, 1, suffix=suffix)[1]
    assert out == [1.0, 1.0, 1.0, _half(0.1)]


GENERIC = """
#include <cuda_fp16.h>
#include <cuda_bf16.h>
__device__ bool aligned(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 3) == 0; }
__device__ __half larger(__half a, __half b) { return a > b ? a : b; }
__device__ __nv_bfloat16 larger(__nv_bfloat16 a, __nv_bfloat16 b) { return a > b ? a : b; }
template <typename T> __device__ T positive(T x) { T zero = 0.; return larger(x, zero); }
template <typename T> __device__ T scaled(T x) { return static_cast<T>(M_2_SQRTPI * M_SQRT1_2) * x; }
template <typename T> __device__ T shifted(T x) { T y = x + static_cast<T>(0.044715); return y; }
extern "C" __global__ void functions(const float* in, float* out) {
  int i = threadIdx.x + blockIdx.x * blockDim.x;
  __half h = __float2half(in[i]);
  __nv_bfloat16 b = __float2bfloat16(in[i]);
  out[8 * i] = __half2float(positive(h));
  out[8 * i + 1] = __half2float(scaled(h));
  out[8 * i + 2] = __half2float(shifted(h));
  out[8 * i + 3] = __bfloat162float(positive(b));
  out[8 * i + 4] = __bfloat162float(scaled(b));
  out[8 * i + 5] = __bfloat162float(shifted(b));
  if (aligned(out)) {
    const int2 last = {6, 7};
    *reinterpret_cast<int2*>(out + 8 * i + 6) = last;
  }
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_generic_functions_round_their_constants_once(tmp_path, target):
    values = [1.0, -2.5, 0.25, -0.0625, 96.0]
    out = kernel_values(
        tmp_path,
        GENERIC,
        target,
        [("f", values), ("f", [0.0] * (8 * len(values)))],
        len(values),
        suffix=".cu",
    )[1]
    factor = 1.1283791670955126 * 0.7071067811865476
    expected = []
    for x in values:
        for narrow in (_half, _bfloat):
            expected += [
                max(x, 0.0),
                narrow(narrow(factor) * x),
                narrow(x + narrow(0.044715)),
            ]
        expected += np.array([6, 7], np.int32).view(np.float32).tolist()
    np.testing.assert_array_equal(np.array(out), np.array(expected, np.float32))
