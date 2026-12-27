"""``fma`` of bfloat16 numbers in HLSL output rounds once. It was refused."""

from __future__ import annotations

import random
import struct
from fractions import Fraction

from tests.test_translator.test_memory_views import _results

KERNEL = """#include <metal_stdlib>
using namespace metal;
kernel void run(device const bfloat* x [[buffer(0)]], device uint* o [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {
  for (uint n = 0; n < 32; n++) o[n] = as_type<ushort>(fma(x[3 * n], x[3 * n + 1], x[3 * n + 2]));
}
"""


def _value(bits):
    return Fraction(struct.unpack("<f", struct.pack("<I", bits << 16))[0])


def _rounded(value):
    """The bits of the bfloat16 number nearest the positive or negative ``value``, ties to even."""
    magnitude = abs(value)
    low = struct.unpack("<I", struct.pack("<f", float(magnitude)))[0] >> 16
    low -= _value(low) > magnitude
    below, above = magnitude - _value(low), _value(low + 1) - magnitude
    nearest = low + (above < below or (above == below and low & 1))
    return nearest | (0x8000 if value < 0 else 0)


def _operands():
    # 1.0078125 * 1.5 lies halfway between two bfloat16 numbers, and the third operand is below binary32's last digit.
    halfway = [(0x3F81, 0x3FC0, c) for c in (0x2F80, 0xAF80, 0x0000)]
    halfway += [(0xBF81, 0x3FC0, c) for c in (0x2F80, 0xAF80)]
    halfway += [(0x3F83, 0x3FC0, c) for c in (0x2F80, 0xAF80)]
    choose = random.Random(1)
    return halfway + [
        tuple(
            choose.randrange(0x3C00, 0x4300) | choose.choice((0, 0x8000))
            for _ in range(3)
        )
        for _ in range(32 - len(halfway))
    ]


def test_fma_rounds_once(tmp_path):
    operands = _operands()
    halves = [half for triple in operands for half in triple]
    words = [low | high << 16 for low, high in zip(halves[::2], halves[1::2])]
    _, results = _results(tmp_path, "directx", KERNEL, ".metal", [words, [0] * 32])
    expected = [_rounded(_value(a) * _value(b) + _value(c)) for a, b, c in operands]
    assert results[:32] == expected
