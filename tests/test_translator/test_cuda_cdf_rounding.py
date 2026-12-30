"""The normal CDF must keep the rounding error of its argument in the lower tail."""

import math
import struct

import pytest

from tests.kernel_value_helpers import kernel_values


def _bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _value(word):
    return struct.unpack("<f", struct.pack("<I", word))[0]


@pytest.mark.parametrize("suffix", (".cu", ".hip"))
@pytest.mark.parametrize("target", ("vulkan", "opengl", "directx"))
def test_normcdff_keeps_the_low_product_when_fma_can_split(tmp_path, suffix, target):
    source = """__global__ void run(const float* src, float* dst) {
        unsigned i = blockIdx.x;
        dst[i + 1] = normcdff(src[i]);
    }"""
    inputs = [
        _bits(x)
        for x in (
            -math.inf,
            -15.0,
            -12.0,
            -10.0,
            -8.0,
            -6.0,
            -3.0,
            -0.7074725032,
            -0.0,
            0.0,
            1.0,
            15.0,
            math.inf,
            math.nan,
        )
    ]
    # Cross the correction threshold, powers of two in x and in x / sqrt(2).
    for power in (1, 2, 4, 8):
        for point in (-power, -power * math.sqrt(2)):
            inputs.extend(_bits(point) + i for i in (-1, 0, 1))
    guard = 0x54FE18AC
    buffers = [("I", inputs), ("I", [guard] * (len(inputs) + 2))]
    saved, out = kernel_values(tmp_path, source, target, buffers, len(inputs), suffix)
    assert saved == inputs
    assert out[0] == out[-1] == guard
    for word, result in zip(inputs, out[1:-1]):
        x = _value(word)
        if math.isnan(x):
            assert math.isnan(_value(result))
            continue
        expected = _bits(0.5 * math.erfc(-x * math.sqrt(0.5)))
        if x == 0 or abs(x) >= 15:
            assert result == expected
        else:
            # The CUDA Math API allows five ULP. An absolute tolerance would
            # accept zero for the entire tail below -6.
            assert abs(result - expected) <= 5, (x, _value(result), _value(expected))
