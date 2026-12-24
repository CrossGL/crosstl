"""Oracle of the ``g_builtin_definitions`` case, in Python's integers and NumPy's binary16 and binary32."""

from __future__ import annotations

import math

import numpy as np

THREADS = 64

__all__ = ["builtin_definition_reference"]


def _signed(value, bits=32):
    value &= (1 << bits) - 1
    return value - (1 << bits) if value >> (bits - 1) else value


def _float(bits):
    return float(np.array([bits], np.uint32).view(np.float32)[0])


def _bits(value):
    return int(np.array([value], np.float32).view(np.uint32)[0])


def _normal(bits):
    return _float((bits & 0x807FFFFF) | ((113 + ((bits >> 23) & 31)) << 23))


def _extract(value, offset, bits, is_signed):
    field = (value >> offset) & ((1 << bits) - 1)
    return _signed(field, bits) if is_signed and bits else field


def _top(value):
    """``findMSB``: the highest bit that differs from the sign, -1 where there is none."""
    return (value if value >= 0 else ~value).bit_length() - 1


def _half_bits(value):
    return int(np.array([value], np.float16).view(np.uint16)[0])


def _half_value(bits):
    return float(np.array([bits & 0xFFFF], np.uint16).view(np.float16)[0])


def _signed_lanes(value, bits):
    """The lanes of ``pack(unpack(value))``: the lowest signed value reads as -1.0, as the one above it does."""
    result = 0
    lowest = 1 << (bits - 1)
    for shift in range(0, 32, bits):
        lane = (value >> shift) & ((1 << bits) - 1)
        result |= (lowest + 1 if lane == lowest else lane) << shift
    return result


def builtin_definition_reference(inputs):
    a = [int(word) for word in inputs]
    out = []
    for i in range(THREADS):
        p, q = a[i], a[i + THREADS]
        n, m = _signed(p), _signed(q)
        offset = q & 31
        bits = (q >> 8) % (33 - offset)
        mask = ((1 << bits) - 1) << offset
        inserted = (p & ~mask) | ((q << offset) & mask)
        out += [_extract(p, offset, bits, False), _extract(p, offset, bits, True)]
        out += [inserted, inserted]
        out += [_extract(q, offset, bits, True), _extract(p, offset, bits, True)]
        out += [(p & -p).bit_length() - 1, _top(p), _top(n)]
        out += [int(f"{p:032b}"[::-1], 2), -1, _top(p >> 7)]
        out += [p + q, (p + q) >> 32, p - q, int(p < q)]
        out += [p * q >> 32, p * q, n * m >> 32, n * m]
        halves = [_normal(word & 0xFC7FE000) for word in (p, q)]
        out += [_half_bits(halves[0]) | _half_bits(halves[1]) << 16]
        restored = p & 0xBFFFBFFF
        out += [_bits(_half_value(restored)), _bits(_half_value(restored >> 16))]
        out += [p, q, _signed_lanes(p, 8), _signed_lanes(q, 16)]
        x = _normal(p)
        fraction, exponent = math.frexp(x)
        part, whole = math.modf(x)
        out += [_bits(fraction), exponent, _bits(math.ldexp(x, q % 121 - 60))]
        out += [_bits(abs(whole)) + round(x), _bits(part + 1.0)]
    return np.array([value & 0xFFFFFFFF for value in out], np.uint32)
