"""Word-based floating point must preserve overloads, locals and buffer names."""

import pytest

from tools.coverage import validators

from .double_values import values

_OVERLOADS = """
__device__ double choose(double a, unsigned long long b) { return -a; }
__device__ unsigned long long choose(unsigned long long a, unsigned long long b) {
    return a ^ b;
}
__device__ double choose(double a, double b) { return fmax(a, b); }
__device__ double choose(unsigned long long a, double b) { return b - a; }
__device__ double choose_f64_1(double a) { return a + a; }

extern "C" __global__ void pick(const double *a, double *out) {
    double choose_f64 = a[0];
    double b = a[1];
    unsigned long long x = 9, y = 3;
    out[0] = choose(choose_f64, x);
    out[1] = choose(choose_f64, b);
    out[2] = choose(x, y);
    out[3] = choose_f64_1(b);
    out[4] = choose(x, b);
}
"""

_HELPERS = """
extern "C" __global__ void apply(const double *cgl_double_div, double *out) {
    double cgl_double_div_fn = cgl_double_div[0];
    double cgl_double_add = cgl_double_div[1];
    out[0] = cgl_double_div_fn / cgl_double_add;
    out[1] = cgl_double_div_fn + cgl_double_add;
    out[2] = cgl_double_div_fn - cgl_double_add;
}
"""


@pytest.mark.parametrize("target", ["metal", "gles", "wgsl"])
@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize(
    "source,inputs,expected",
    [
        pytest.param(
            _OVERLOADS,
            [1.5, -2.25],
            [-1.5, 1.5, 10.0, -4.5, -11.25],
            id="overloads",
        ),
        pytest.param(_HELPERS, [8.0, 2.0], [4.0, 10.0, 6.0], id="helpers"),
    ],
)
def test_disambiguate_64_bit_names(tmp_path, source, inputs, expected, suffix, target):
    if not validators.available("wgsl" if target == "wgsl" else "glsl"):
        pytest.skip("needs the target validator")
    guard = 123.25
    buffers = [("d", inputs), ("d", [guard] * (len(expected) + 1))]
    got = values(tmp_path, source, target, buffers, 1, suffix)
    assert got == [inputs, expected + [guard]]
