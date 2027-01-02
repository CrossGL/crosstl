"""Binary64 rounding to an integral value with halfway cases away from zero (C11 7.12.9.6 ``round``), in word
arithmetic.

CUDA, HIP and OpenCL C programs write ``round`` on ``double`` values, which the importers spell ``__cgl_round_away``
(the ``round_away`` rule family, :mod:`..rule_table`). The family's binary32 helper rounds with ``trunc``, ``abs``
and ``sign``, but GLSL.std.450 ``Trunc`` takes 16- and 32-bit operands only and DXIL has no binary64 ``Round_z``, so
the binary64 helper works on the two words of the value instead:

* ``|x| < 1``: ``+-1`` from 0.5 on and ``+-0`` below it, with the sign of ``x``;
* ``|x| >= 2^52``, infinities and NaNs: ``x`` itself, after quieting a signalling NaN;
* otherwise the bit of weight 0.5 is added to the significand, the carry propagating into the exponent, and the
  fraction bits are cleared, unless they are all zero already.

HLSL declares ``floor``, ``ceil``, ``trunc`` and ``round`` for ``float`` only, and DXC converts a ``double`` operand
without an error, so HLSL output calls helpers for them too. ``trunc`` clears the fraction bits, and the others
compare the operand with it, which is exact.

The results are exact; ``tests/conformance/libm64_accuracy.py`` compares them with a decimal reference.
"""

from __future__ import annotations

from .bits import BITS, HIGH, LOW, PREFIX

__all__ = ["CEIL", "FLOOR", "ROUND_AWAY", "ROUND_EVEN", "TRUNC", "sources"]

ROUND_AWAY = PREFIX + "round_away"
TRUNC = PREFIX + "trunc"
FLOOR = PREFIX + "floor"
CEIL = PREFIX + "ceil"
ROUND_EVEN = PREFIX + "round_even"

_ROUND_AWAY = f"""double {ROUND_AWAY}(double x) {{
    uint hx = {HIGH}(x);
    uint lx = {LOW}(x);
    uint sign = hx & 0x80000000u;
    int e = int((hx & 0x7FFFFFFFu) >> 20u) - 1023;
    if (e < 0) {{
        if (e == -1) {{
            return {BITS}(sign | 0x3FF00000u, 0u);
        }}
        return {BITS}(sign, 0u);
    }}
    if (e >= 52) {{
        if (e == 1024 && ((hx & 0x000FFFFFu) | lx) != 0u) {{
            return {BITS}(hx | 0x00080000u, lx);
        }}
        return x;
    }}
    if (e < 20) {{
        uint high_fraction = 0x000FFFFFu >> uint(e);
        if (((hx & high_fraction) | lx) == 0u) {{
            return x;
        }}
        return {BITS}((hx + (0x00080000u >> uint(e))) & ~high_fraction, 0u);
    }}
    uint low_fraction = 0xFFFFFFFFu >> uint(e - 20);
    if ((lx & low_fraction) == 0u) {{
        return x;
    }}
    uint low = lx + (1u << uint(51 - e));
    if (low < lx) {{
        hx += 1u;
    }}
    return {BITS}(hx, low & ~low_fraction);
}}"""


_TRUNC = f"""double {TRUNC}(double x) {{
    uint hx = {HIGH}(x);
    int e = int((hx & 0x7FFFFFFFu) >> 20u) - 1023;
    if (e < 0) {{
        return {BITS}(hx & 0x80000000u, 0u);
    }}
    if (e >= 52) {{
        return x;
    }}
    if (e < 20) {{
        return {BITS}(hx & ~(0x000FFFFFu >> uint(e)), 0u);
    }}
    return {BITS}(hx, {LOW}(x) & ~(0xFFFFFFFFu >> uint(e - 20)));
}}"""

_FLOOR = f"""double {FLOOR}(double x) {{
    double t = {TRUNC}(x);
    return t > x ? t - 1.0 : t;
}}"""

_CEIL = f"""double {CEIL}(double x) {{
    double t = {TRUNC}(x);
    return t < x ? t + 1.0 : t;
}}"""

# A value halfway between two integers keeps the even one, whose half is an integer.
_ROUND_EVEN = f"""double {ROUND_EVEN}(double x) {{
    double t = {TRUNC}(x);
    double part = x - t;
    double half = t * 0.5;
    if (part > 0.5 || (part == 0.5 && {TRUNC}(half) != half)) {{
        return t + 1.0;
    }}
    if (part < -0.5 || (part == -0.5 && {TRUNC}(half) != half)) {{
        return t - 1.0;
    }}
    return t;
}}"""


def sources() -> list[tuple[str, str]]:
    """``(name, CrossGL definition)`` of the rounding helpers, each after the helpers it calls."""
    return [
        (ROUND_AWAY, _ROUND_AWAY),
        (TRUNC, _TRUNC),
        (FLOOR, _FLOOR),
        (CEIL, _CEIL),
        (ROUND_EVEN, _ROUND_EVEN),
    ]
