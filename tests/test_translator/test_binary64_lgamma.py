"""Signs at the exact positive zeros of log gamma and on either side."""

import math
import struct

import pytest

from tests.test_translator.test_memory_views import _results


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_log_gamma_returns_positive_zero_at_one_and_two(tmp_path, suffix):
    operands = [
        1.0,
        2.0,
        0.0,
        -0.0,
        -1.0,
        math.inf,
        -math.inf,
        math.nan,
        math.nextafter(1.0, 0.0),
        math.nextafter(1.0, 2.0),
        math.nextafter(2.0, 1.0),
        math.nextafter(2.0, 3.0),
    ]
    source = """__global__ void evaluate(const double* a, double* r) {
        for (int i = 0; i < 12; ++i) r[i] = lgamma(a[i]);
    }"""
    inputs = list(struct.unpack("<24I", struct.pack("<12d", *operands)))
    guard = [0xBEAD3210, 0xA5C0FFEE]
    read, result = _results(
        tmp_path,
        "vulkan",
        source,
        suffix,
        [inputs, [0xFFFFFFFF] * 24 + guard],
    )
    assert read == inputs
    assert result[-2:] == guard
    assert result[:4] == [0, 0, 0, 0]
    values = struct.unpack("<12d", struct.pack("<24I", *result[:-2]))
    assert values[2:7] == (math.inf,) * 5
    assert math.isnan(values[7])
    # Rounded from MPFR at 208 bits for the adjacent binary64 inputs.
    assert values[8:] == pytest.approx(
        (
            6.408381213480008e-17,
            -1.2816762426960008e-16,
            -9.387698065543117e-17,
            1.8775396131086244e-16,
        ),
        rel=1.5e-14,
        abs=0.0,
    )
