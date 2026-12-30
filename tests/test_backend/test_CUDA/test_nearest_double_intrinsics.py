"""CUDA's and HIP's functions that round a double to nearest, convert to nearest, or split a double into words."""

import math
import struct

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
from tools.coverage import validators

SOURCE = """
__global__ void k(double* o, const double* a, const int* n) {
    int i = blockIdx.x;
    double x = a[2 * i], y = a[2 * i + 1];
    int s = n[i];
    unsigned u = (unsigned)s;
    double* r = o + 16 * i;
    r[0] = __dadd_rn(x, y);
    r[1] = __dsub_rn(x, y);
    r[2] = __dmul_rn(x, y);
    r[3] = __ddiv_rn(x, y);
    r[4] = __drcp_rn(y);
    r[5] = __dsqrt_rn(fabs(x));
    r[6] = __float_as_uint(__double2float_rn(x));
    r[7] = __int2double_rn(s);
    r[8] = __uint2double_rn(u);
    r[9] = __ll2double_rn((long long)s * 4294967297LL);
    r[10] = __ull2double_rn((unsigned long long)u << 32);
    // Mesa converts an integer to double where it reads double(float(s)), so compare the bits.
    r[11] = __float_as_uint(__int2float_rn(s));
    r[12] = __float_as_uint(__uint2float_rn(u));
    r[13] = __double2hiint(x);
    r[14] = __double2loint(x);
    r[15] = __hiloint2double(__double2hiint(x), __double2loint(y));
}
"""
HEADERS = {".cu": "cuda_runtime.h", ".hip": "hip/hip_runtime.h"}
VALUES = [(1.0, 3.0), (-2.5, 0.1), (1e10 / 3.0, -7.0), (123456.789, 1e-3)]
NUMBERS = [5, -3, 16777217, -2147483647]


def _words(value):
    return struct.unpack("<ii", struct.pack("<d", value))


def _float_bits(value):
    return float(struct.unpack("<I", struct.pack("<f", value))[0])


def _expected(x, y, s):
    u = s & 0xFFFFFFFF
    low, high = _words(x)
    joined = struct.unpack("<d", struct.pack("<ii", _words(y)[0], high))[0]
    return [
        x + y,
        x - y,
        x * y,
        x / y,
        1.0 / y,
        math.sqrt(abs(x)),
        _float_bits(x),
        float(s),
        float(u),
        float(s * 4294967297),
        float(u << 32),
        _float_bits(s),
        _float_bits(u),
        float(high),
        float(low),
        joined,
    ]


@pytest.mark.parametrize("suffix", sorted(HEADERS))
@pytest.mark.parametrize("target, language", [("opengl", "glsl"), ("vulkan", "spirv")])
def test_values(tmp_path, suffix, target, language):
    if not validators.available(language):
        pytest.skip(f"no validator for {language}")
    source = f"#include <{HEADERS[suffix]}>\n{SOURCE}"
    buffers = [
        ("d", [0.0] * 64),
        ("d", [value for pair in VALUES for value in pair]),
        ("i", NUMBERS),
    ]
    result = kernel_values(
        tmp_path,
        source,
        target,
        buffers,
        len(VALUES),
        suffix=suffix,
        source_options={"threadgroup_size": [1, 1, 1]},
    )[0]
    expected = [
        value for (x, y), s in zip(VALUES, NUMBERS) for value in _expected(x, y, s)
    ]
    assert list(result) == expected


@pytest.mark.parametrize("suffix", sorted(HEADERS))
@pytest.mark.parametrize(
    "call, text",
    [
        # Each operand has the type of the parameter, so two floats are added as doubles.
        ("__dadd_rn(f, f)", "(f64(f) + f64(f))"),
        ("__fma_rn(f, x, 1.0)", "fma(f64(f), x, f64(1.0))"),
        ("__drcp_rn(x)", "(f64(1.0) / x)"),
        ("__uint2double_rn(i)", "f64(u32(i))"),
        ("__fmaf_ieee_rn(f, f, f)", "fma(f, f, f)"),
    ],
)
def test_text(tmp_path, suffix, call, text):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(
        f"#include <{HEADERS[suffix]}>\n"
        "__global__ void k(double* o, const double* a, const float* b, int i) {\n"
        f"    double x = a[0]; float f = b[0]; o[0] = {call};\n}}\n"
    )
    code = crosstl.translate(str(path), "cgl", format_output=False)
    assert text.replace(" ", "") in code.replace(" ", "")


def test_double2half_rn_is_double2half(tmp_path):
    texts = []
    for name in ("__double2half", "__double2half_rn"):
        path = tmp_path / f"{name}.cu"
        path.write_text(
            "#include <cuda_fp16.h>\n"
            "__global__ void k(half* o, const double* a) { o[0] = NAME(a[0]); }\n".replace(
                "NAME", name
            )
        )
        texts.append(crosstl.translate(str(path), "cgl", format_output=False))
    assert texts[1].replace("double2half_rn", "double2half") == texts[0]
