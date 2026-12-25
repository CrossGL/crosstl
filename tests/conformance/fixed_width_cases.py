"""Oracle of the ``m_fixed_width_functions`` cases.

MSL 3.2 section 6.13 defines ``absdiff``, ``addsat``, ``hadd``, ``madhi``, ``madsat``, ``mulhi``, ``rhadd``,
``rotate`` and ``subsat`` by exact integer arithmetic in the type of the operands, which Python's integers compute
directly. ``mul24`` and ``mad24`` are given operands of 24 bits, for which their products are the 32-bit ones.
"""

from __future__ import annotations

import numpy as np

THREADS = 64

__all__ = ["narrow_and_int_reference", "wide_reference"]


def _fit(value, bits, is_signed):
    value &= (1 << bits) - 1
    return value - (1 << bits) if is_signed and value >> (bits - 1) else value


def _row(x, y, z, bits, is_signed):
    """The results of the nine functions on the operands' bits, in the order the kernels store them."""
    x, y, z = (_fit(value, bits, is_signed) for value in (x, y, z))
    low, high = (
        (-(1 << bits - 1), (1 << bits - 1) - 1) if is_signed else (0, (1 << bits) - 1)
    )

    def saturate(value):
        return max(low, min(high, value))

    pattern, count = x & ((1 << bits) - 1), y % bits
    rotated = pattern << count | pattern >> (bits - count)
    return [
        abs(x - y),
        saturate(x + y),
        (x + y) >> 1,
        _fit((x * y >> bits) + z, bits, is_signed),
        saturate(x * y + z),
        x * y >> bits,
        (x + y + 1) >> 1,
        _fit(rotated, bits, is_signed),
        saturate(x - y),
    ]


def _words(values):
    return np.array([value & 0xFFFFFFFF for value in values], np.uint32)


def narrow_and_int_reference(inputs):
    """Sixty words per thread: six scalar types, then vectors and the 24-bit products."""
    a = [int(word) for word in inputs]
    out = []
    for i in range(THREADS):
        p, q, r = a[i], a[i + THREADS], a[(i + 17) % THREADS]
        for bits in (32, 16, 8):
            for is_signed in (True, False):
                out += _row(p, q, r, bits, is_signed)
        out += [_row(q, r, 0, 32, True)[1], _row(r, p, 0, 32, True)[1]]
        out += [_row(q, r, 0, 16, True)[8], r * q >> 32]
        out += [(p & 0xFFFFFF) * (q & 0xFFFFFF) + r]
        out += [(_fit(p, 32, True) >> 8) * (_fit(q, 32, True) >> 8)]
    return _words(out)


def wide_reference(inputs):
    """Thirty-six words per thread: the low and high words of nine ``long`` and nine ``ulong`` results."""
    a = [int(word) for word in inputs]
    out = []
    for i in range(THREADS):
        p = a[i] << 32 | a[i + 64]
        q = a[(i + 31) % 64] << 32 | a[(i + 5) % 64]
        r = a[(i + 17) % 64] << 32 | a[(i + 3) % 64]
        for is_signed in (True, False):
            for value in _row(p, q, r, 64, is_signed):
                out += [value, value >> 32]
    return _words(out)
