"""The bfloat16 conversions that CUDA's and HIP's headers declare under the same names."""

import numpy as np
import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

HEADERS = {
    ".cu": ("cuda_bf16.h", "__nv_bfloat16"),
    ".hip": ("hip/hip_bf16.h", "__hip_bfloat16"),
}

SOURCE = """
#include <HEADER>
extern "C" __global__ void k(unsigned* o, const unsigned* bits, const float* f) {
  for (int i = 0; i < COUNT; ++i) {
    TYPE read = __ushort_as_bfloat16((unsigned short) bits[i]);
    o[3 * i] = __bfloat16_as_ushort(read);
    o[3 * i + 1] = __bfloat16_as_ushort(__float2bfloat16(f[i])) ^ 0x8000;
    o[3 * i + 2] = __float_as_uint(__bfloat162float(read) * 2.0f);
  }
}
"""

BITS = [0x3F80, 0xC049, 0x0000, 0x8000, 0x7F7F, 0x4000]
FLOATS = [1.0, -3.14159, 1 + 2**-8, 1 + 3 * 2**-8, 1e38, 0.1]


def _bfloat16(value):
    word = int(np.array(value, "<f4").view("<u4"))
    high, rest = word >> 16, word & 0xFFFF
    return high + (rest > 0x8000 or (rest == 0x8000 and high & 1))


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("suffix", HEADERS)
def test_bits_and_floats_convert(tmp_path, suffix, target):
    header, name = HEADERS[suffix]
    source = SOURCE.replace("HEADER", header).replace("TYPE", name)
    out = kernel_values(
        tmp_path,
        source.replace("COUNT", str(len(BITS))),
        target,
        [("I", [0] * 3 * len(BITS)), ("I", BITS), ("f", FLOATS)],
        1,
        suffix=suffix,
    )[0]
    expected = []
    for bits, number in zip(BITS, FLOATS):
        doubled = np.array(bits << 16, "<u4").view("<f4") * np.float32(2)
        expected += [bits, _bfloat16(number) ^ 0x8000, int(doubled.view("<u4"))]
    assert out == expected


@pytest.mark.parametrize("target", ["metal", "opencl", "cuda", "hip"])
def test_hip_conversions_reach_the_other_targets(tmp_path, target):
    path = tmp_path / "convert.hip"
    path.write_text("""
        #include <hip/hip_bf16.h>
        extern "C" __global__ void k(__hip_bfloat16* o, const __hip_bfloat16* a, const float* f) {
          o[0] = __float2bfloat16(f[1] + __bfloat162float(a[0]));
        }
    """)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "f[1]" in code
