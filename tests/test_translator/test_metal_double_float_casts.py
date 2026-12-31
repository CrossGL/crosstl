"""Preserve explicit float rounding in CUDA and HIP binary64 conversions."""

import math
import re
import struct

import pytest

from .double_values import assert_same_values, has_no_double
from .test_byte_address_buffers import _run_metal
from .test_metal_double_conversions import _kernel, _translate

_E4M3 = """
#include <cuda_fp8.h>
extern "C" __global__ void both(const __nv_fp8_e4m3* x, double* wide,
                               const double* y, __nv_fp8_e4m3* narrow) {
    unsigned i = threadIdx.x;
    wide[i] = __half2float(__nv_cvt_fp8_to_halfraw(x[i].__x, __NV_E4M3));
    narrow[i] = __nv_fp8_e4m3((float)y[i]);
}
"""


def test_cuda_fp8_conversions_use_the_float_intermediate(tmp_path):
    mixed = _E4M3 + _kernel("double", "double", "y[i] = x[i] * x[i];", name="square")
    for code in (
        _translate(tmp_path, "cu", _E4M3),
        _translate(tmp_path, "cu", mixed, "both"),
    ):
        assert "const device uchar* x" in code
        assert "device uint64_t* wide" in code
        assert "const device uint64_t* y" in code
        assert "device uchar* narrow" in code
        assert "cgl_binary64_from_float(float(cgl_fp8_e4m3_to_float(" in code
        assert "cgl_float_to_fp8_e4m3(cgl_binary64_to_float(y[i]))" in code
        assert not re.search(r"\b(double|__nv_fp8_e4m3)\b", code)
    assert has_no_double(_translate(tmp_path, "cu", mixed))


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_float_cast_at_call_or_local_evaluates_the_index_once(tmp_path, suffix):
    source = "__device__ float square(float x) { return x*x; }\n" + _kernel(
        "double",
        "float",
        """
        unsigned cgl_binary64_to_float = i;
        float v = (float)x[i * 3];
        y[i] = square(float(x[cgl_binary64_to_float++])) + v;
        """,
    )
    code = _translate(tmp_path, suffix, source)
    assert "float v = cgl_binary64_to_float_1(x[i * 3]);" in code
    assert "square(cgl_binary64_to_float_1(x[cgl_binary64_to_float++]))" in code
    assert code.count("cgl_binary64_to_float++") == 1


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_float_helper_result_widens_after_the_cast(tmp_path, suffix):
    source = "__device__ float scale(float v) { return v * 0.5f; }\n" + _kernel(
        "float", "double", "y[i] = (float)scale(x[i * 3]);"
    )
    code = _translate(tmp_path, suffix, source)
    assert "y[i] = cgl_binary64_from_float(float(scale(x[i * 3])));" in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize(
    "prefix,src,dst,expr",
    [
        ("", "double", "float", "float(x[i] + x[i])"),
        ("", "double", "double", "float((float)x[i])"),
        (
            "__device__ int next_int(int x) { return x + 1; }",
            "int",
            "double",
            "float(next_int(x[i]))",
        ),
        ("typedef int f32;", "double", "float", "f32(x[i])"),
        ("__device__ int f32(int x) { return x + 1; }", "int", "double", "f32(x[i])"),
        (
            "__device__ float asfloat(unsigned x) { return 0; }",
            "double",
            "float",
            "(float)x[i]",
        ),
    ],
)
def test_other_casts_and_names_compute_in_integers(
    tmp_path, suffix, prefix, src, dst, expr
):
    source = prefix + "\n" + _kernel(src, dst, f"y[i] = {expr};")
    assert has_no_double(_translate(tmp_path, suffix, source))
    # Mesa takes the ``float`` of a ``double`` for the ``double``, so every value here is a ``float``.
    items = [3, -7, 0, 1000] if src == "int" else [1.5, -0.0, 2.0**90, 0.375]
    buffers = [(src[0], items), (dst[0], [9.0] * 4)]
    assert_same_values(tmp_path, source, buffers, 4, "." + suffix)


def test_fp8_double_boundaries_on_metal(tmp_path):
    code = _translate(tmp_path, "cu", _E4M3)
    # The CUDA half conversion canonicalizes both E4M3 NaNs to float 0x7fffffff.
    x = bytes([0x00, 0x80, 0x01, 0x38, 0x39, 0x7E, 0xFE, 0x7F, 0xFF])
    wide = struct.pack(
        "<7d2Q",
        0.0,
        -0.0,
        2.0**-9,
        1.0,
        1.125,
        448.0,
        -448.0,
        0x7FFFFFFFE0000000,
        0x7FFFFFFFE0000000,
    )
    # Just above the midpoint in double, the cast to float lands on the tie.
    tie = 1.0625
    y = struct.pack(
        "<9d",
        0.0,
        -0.0,
        tie,
        math.nextafter(tie, math.inf),
        tie + 2.0**-23,
        2.0**-9,
        math.inf,
        -math.inf,
        math.nan,
    )
    narrow = bytes([0x00, 0x80, 0x38, 0x38, 0x39, 0x01, 0x7E, 0xFE, 0x7F])
    guard = b"\x5a" * 32
    buffers = {
        "x": x + guard,
        "wide": b"\xa5" * len(wide) + guard,
        "y": y + guard,
        "narrow": b"\xa5" * len(narrow) + guard,
    }
    expected = dict(buffers, wide=wide + guard, narrow=narrow + guard)
    assert _run_metal(code, buffers, threads=len(x)) == expected
