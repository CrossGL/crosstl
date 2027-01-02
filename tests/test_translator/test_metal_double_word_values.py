"""Collision, rounding and exceptional-value checks on the Apple device."""

import struct
from fractions import Fraction

import pytest

from .test_byte_address_buffers import _run_metal
from .test_metal_double_conversions import _translate
from .test_metal_double_word_kernels import _check_vulkan
from .test_software_double_contract import CASES, KERNEL
from .test_software_double_names import _HELPERS, _OVERLOADS
from .test_software_double_programs import ITEMS

_GUARD = bytes.fromhex("5bdfe90ac48be88a")


def _buffers(inputs, results, *, name="a", fmt="d"):
    src = struct.pack(f"<{len(inputs)}{fmt}", *inputs)
    expected = struct.pack(f"<{len(results)}{fmt}", *results)
    values = {name: src, "out": bytes([0xD5]) * len(expected) + _GUARD}
    return values, dict(values, out=expected + _GUARD)


def _rounding(split):
    code = KERNEL.replace("blockIdx", "threadIdx")
    src = [value for row in CASES for value in row[:3]]
    result = [row[-1] for row in CASES]
    if split:
        # A function with explicit rounding is precise. The explicit
        # fused call in it still rounds once.
        code = code.replace(
            "out[i] = x*y + z;",
            """
            out[3*i] = __dadd_rn(__dmul_rn(x, y), z);
            out[3*i+1] = x*y + z;
            out[3*i+2] = __fma_rn(x, y, z);
            """,
        )
        result = []
        for x, y, z, fused in CASES:
            pair = x * y + z
            result.extend([pair, pair, fused])
    return code, len(CASES), _buffers(src, result)


def _aliases():
    source = """
    __device__ int f64(int x) { return x + 1; }
    __device__ double cgl_double_add(double a, double b) { return a - b; }
    extern "C" __global__ void k(const double* a, double* out) {
        out[0] = a[0] + a[1] * a[2];
        out[1] = f64(5);
        out[2] = cgl_double_add(a[0], a[1]);
        out[3] = a[3] + (double)(float)a[0];
    }
    """
    x, y, z, w = ITEMS[:4]
    fused = float(Fraction(x) + Fraction(y) * Fraction(z))
    return source, 1, _buffers(ITEMS, [fused, 6.0, x - y, w + x])


def _nans(suffix):
    # Both operands are NaNs, one signalling. Check payload, sign and
    # quiet bit without loading the signalling word into a host float.
    source = """
    extern "C" __global__ void k(const double* a, double* out) {
        unsigned i = threadIdx.x;
        double x = a[i], y = a[1 - i];
        out[17*i] = x + y;
        out[17*i+1] = 1.0 - x;
        out[17*i+2] = x * y;
        out[17*i+3] = 1.0 / x;
        out[17*i+4] = sqrt(x);
        out[17*i+5] = fmod(x, y);
        out[17*i+6] = fma(x, 1.0, y);
        out[17*i+7] = fma(1.0, x, y);
        out[17*i+8] = fma(1.0, 1.0, x);
        out[17*i+9] = ceil(x);
        out[17*i+10] = floor(x);
        out[17*i+11] = trunc(x);
        out[17*i+12] = round(x);
        out[17*i+13] = fabs(x);
        out[17*i+14] = -x;
        out[17*i+15] = fmin(x, y);
        out[17*i+16] = fmax(x, y);
    }
    """
    words = [0xFFF0000000000173, 0x7FF8FFFEFFFDFFFC]
    sign = 1 << 63
    quiet = 1 << 51
    expected = []
    for x, y in (words, reversed(words)):
        absolute = x if suffix == "cu" else x & ~sign
        expected.extend([x | quiet] * 13 + [absolute, x ^ sign, y | quiet, y | quiet])
    return source, 2, _buffers(words, expected, fmt="Q")


def _cases():
    for suffix in ("cu", "hip"):
        for name, case in (
            ("ordinary", _rounding(False)),
            ("precise", _rounding(True)),
            ("aliases", _aliases()),
            ("nans", _nans(suffix)),
            (
                "overloads",
                (
                    _OVERLOADS,
                    1,
                    _buffers([1.5, -2.25], [-1.5, 1.5, 10.0, -4.5, -11.25]),
                ),
            ),
            (
                "helpers",
                (
                    _HELPERS,
                    1,
                    _buffers([8.0, 2.0], [4.0, 10.0, 6.0], name="cgl_double_div"),
                ),
            ),
        ):
            yield pytest.param(suffix, *case, id=f"{name}-{suffix}")


_WORD_CASES = pytest.mark.parametrize(
    "suffix, source, threads, example", list(_cases())
)


@_WORD_CASES
def test_word_values_on_metal(tmp_path, suffix, source, threads, example):
    buffers, expected = example
    code = _translate(tmp_path, suffix, source)
    assert _run_metal(code, buffers, threads=threads) == expected


@_WORD_CASES
def test_word_values_on_vulkan(tmp_path, suffix, source, threads, example):
    _check_vulkan(tmp_path, suffix, source, threads, *example)
