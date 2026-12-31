"""Bessel Y1 at tiny positive arguments."""

import math
import struct

import pytest

from tests.test_translator.test_memory_views import _results


def _words(values):
    return list(struct.unpack("<16I", struct.pack("<8d", *values)))


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_y1_when_the_reciprocal_overflows(tmp_path, suffix):
    # At the boundary 1/x overflows, but -2/(pi*x) is finite. Both device libraries
    # agree bit for bit with MPFR at 208 bits rounded to binary64 for these arguments.
    x = 2.0**-1024
    operands = [
        0.0,
        -0.0,
        x * 0.5,
        x * 0.64,
        x * 0.75,
        math.nextafter(x, 0.0),
        x,
        math.nextafter(x, math.inf),
    ]
    expected = [
        -math.inf,
        -math.inf,
        -math.inf,
        -1.7881984285981436e308,
        -1.5259293257370818e308,
        -1.1444469943028123e308,
        -1.1444469943028113e308,
        -1.1444469943028103e308,
    ]
    source = """__global__ void bessel(const double* a, double* r) {
        for (int i = 0; i < 8; ++i) r[i] = y1(a[i]);
    }"""
    guard = [0x23456789, 0xABCDEF01]
    read, result = _results(
        tmp_path,
        "vulkan",
        source,
        suffix,
        [_words(operands), [0xFFFFFFFF] * 16 + guard],
    )
    assert read == _words(operands)
    assert result == _words(expected) + guard
