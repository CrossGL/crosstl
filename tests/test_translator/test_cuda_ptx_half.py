"""CUDA's cvt.rn.f16.f32 writes half bits to a 16-bit register, even for an integer lvalue."""

import math
import struct

import pytest

import crosstl
from crosstl.backend.import_refusals import CudaImportRefused
from tests.kernel_value_helpers import kernel_values

SOURCE = r"""
#include <cuda_fp16.h>
#include <stdint.h>
static __device__ uint16_t raw(float f) {
    unsigned short dst;
    asm ("{ cvt.rn.f16.f32 %0, %1; }\n" : "=h"(dst) : "f"(f));
    return dst;
}
static __device__ uint16_t raw_union(float f) {
    union { uint32_t word; uint16_t lane[2]; } tmp;
    asm volatile("cvt.rn.f16.f32 %0, %1;\n" : "=h"(tmp.lane[0]) : "f"(f));
    return tmp.lane[0];
}
__global__ void eval(const float* values, uint32_t* result) {
    int i = threadIdx.x;
    result[3*i] = raw(values[i]);
    result[3*i+1] = raw_union(values[i]);
    result[3*i+2] = (unsigned int)(float)static_cast<half>(raw_union(values[i]));
}
"""


def _translate(tmp_path, text):
    path = tmp_path / "convert.cu"
    path.write_text(text)
    return crosstl.translate(str(path), backend="cgl", format_output=False)


def test_a_half_result_in_an_integer_register_keeps_its_encoding(tmp_path):
    code = _translate(tmp_path, SOURCE)
    assert code.count("packHalf2x16(") == 2
    assert "tmp.lane[0] = " in code
    assert "f16(raw_union(" in code
    assert "asm" not in code


def _bits(x):
    # cuda_fp16.hpp uses 0x7fff for either sign of NaN.
    if math.isnan(x):
        return 0x7FFF
    if abs(x) >= 65520:
        return 0xFC00 if x < 0 else 0x7C00
    return int.from_bytes(struct.pack("<e", x), "little")


@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl", "wgsl", "slang"])
def test_half_bits_survive_a_union_store_and_later_numeric_cast(tmp_path, target):
    values = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        1 / 3,
        -1 / 3,
        2**-25,
        2**-25 + 2**-36,
        -(2**-24),
        2**-24,
        2**-14 - 2**-24,
        2**-14,
        1 + 2**-11,
        1 + 3 * 2**-11,
        65504.0,
        65519.0,
        65520.0,
        65536.0,
        -65504.0,
        -65520.0,
        math.inf,
        -math.inf,
        math.nan,
        -math.nan,
        100.0,
        0.5,
        0.7,
        0.1,
        3.14159,
        1e-14,
        2**-126,
        -(2**-126),
    ]
    expected = []
    for value in values:
        bits = _bits(struct.unpack("<f", struct.pack("<f", value))[0])
        # The integer returned by the helper is then converted to half numerically.
        numeric = int(struct.unpack("<e", struct.pack("<e", bits))[0])
        expected.extend([bits, bits, numeric])
    guards = [0xCECECECE, 0x12345678]
    _, results = kernel_values(
        tmp_path,
        SOURCE,
        target,
        [("f", values), ("I", [0] * len(expected) + guards)],
        1,
        suffix=".cu",
        source_options={"threadgroup_size": [len(values), 1, 1]},
    )
    assert list(results) == expected + guards


@pytest.mark.parametrize(
    "old,new",
    [
        ("cvt.rn.", "cvt.rz."),
        ("cvt.rn.", "cvt.rn.ftz."),
        ("cvt.rn.", "cvt.rn.sat."),
        ("%0, %1;", "%1, %0;"),
        ("%0, %1;", "%0, %1; bar.sync 0;"),
        ('"=h"', '"+h"'),
        ('"=h"', '"=r"'),
        ('"f"(f)', '"f"(f) : "memory"'),
        ('"f"(f)', '"f"(f), "f"(f)'),
        ('"f"(f)', '"f"(f++)'),
        ("unsigned short dst", "unsigned int dst"),
        ("uint16_t lane[2]", "uint32_t lane[2]"),
        ('"=h"(tmp.lane[0])', '"=h"(tmp.lane[2])'),
        ('"=h"(tmp.lane[0])', '"=h"(tmp.lane[(int)f])'),
        ('"=h"(tmp.lane[0])', '"=h"(tmp.lane[01])'),
        ('"=h"(tmp.lane[0])', '"=h"(tmp.lane[1234567890])'),
        ("raw(float f)", "raw(double f)"),
        ("raw(float f)", "raw(volatile float f)"),
        ('"=h"(dst)', '[result] "=h"(dst)'),
        ('"f"(f)', '[value] "f"(f)'),
        ("unsigned short dst", "short dst"),
        ("unsigned short dst", "unsigned short dst[1]"),
        ("unsigned short dst", "unsigned short dst; int packHalf2x16 = 0"),
        ("unsigned short dst", "unsigned short dst; int floatBitsToUint = 0"),
    ],
)
def test_other_inline_assembly_still_refuses(tmp_path, old, new):
    assert old in SOURCE
    with pytest.raises(CudaImportRefused, match="inline PTX"):
        _translate(tmp_path, SOURCE.replace(old, new))


@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl", "wgsl"])
def test_writing_an_upper_half_does_not_change_the_low_lane(tmp_path, target):
    source = r"""
#include <stdint.h>
__global__ void eval(uint32_t* result) {
    float x = -1.5f;
    union { uint32_t word; uint16_t lane[2]; } tmp;
    tmp.word = 0x12345678u;
    asm volatile("cvt.rn.f16.f32 %0, %1;" : "=h"(tmp.lane[1]) : "f"(x));
    result[0] = tmp.word;
}
"""
    (result,) = kernel_values(
        tmp_path, source, target, [("I", [0, 0xCECECECE])], 1, suffix=".cu"
    )
    assert list(result) == [0xBE005678, 0xCECECECE]
