"""A correctly rounded binary64 square root in binary64 arithmetic, for the helpers that need one, ``cbrt`` and ``hypot``.

``asin``, ``acos``, ``asinh`` and ``acosh`` take square roots of binary64 values. GLSL and SPIR-V declare ``sqrt``
for ``double``, but give double-precision operations no precision beyond that of single precision (GLSL 4.60
section 4.7.1), and DXIL has no binary64 square root, so the helpers compute their own from the operations the
package already relies on (correctly rounded addition, subtraction, multiplication and division, :mod:`.bits`).

``x = m 2^(2k)`` with ``1 <= m < 4`` (a subnormal ``x`` is scaled by 2^54 first). Four Newton steps
``y <- (y + m / y) / 2`` from a linear seed with a relative error below 7 % leave ``y`` within 0.75 ulp of
``sqrt(m)``: the iteration's own error is below 2^-80, and the last step rounds twice. The residual ``m - y^2`` is
then computed with Dekker's product (Veltkamp's split, no fused multiply-add) and Sterbenz's lemma, exactly wherever
it decides the result, and compared with ``y 2^-52``, which tells whether ``sqrt(m)`` lies within half an ulp of
``y``, above it or below it (Tuckerman's test). The result is ``y``, or ``y`` moved by one ulp, scaled by ``2^k``
exactly. HLSL output calls it for every ``sqrt`` of a ``double`` too, which DXC would convert to ``float``.

``cbrt`` divides the exponent by three in the bits, takes a polynomial step to 23 bits and a Newton step whose division
rounds once (B. Evans' version of fdlibm's s_cbrt.c, within 0.67 ulp). ``hypot`` scales both operands by a power of two
where a square could leave the range, and adds the rounding errors of the squares (Veltkamp's split) under the root, so
it stays within one ulp. An infinite operand gives infinity even beside a NaN (C99 F.9.4.3).
"""

from __future__ import annotations

from .bits import ABS, BITS, HIGH, LOW, PREFIX, SCALE, WITH_HIGH, render

__all__ = ["CBRT", "HYPOT", "SQRT", "sources"]

SQRT = PREFIX + "sqrt"
CBRT = PREFIX + "cbrt"
HYPOT = PREFIX + "hypot"

_CONSTANTS = {
    # 2^27 + 1, Veltkamp's splitting factor for 53-bit significands.
    "SPLIT": (0x41A00000, 0x02000000),
    "TWO54": (0x43500000, 0),
    "TWO_M52": (0x3CB00000, 0),
    "NAN": (0x7FF80000, 0),
    "INFINITY": (0x7FF00000, 0),
    "TWO700": (0x6BB00000, 0),
    "TWO_M700": (0x14300000, 0),
    "P0": (0x3FFE03E6, 0x0F61E692),
    "P1": (0xBFFE28E0, 0x92F02420),
    "P2": (0x3FF9F160, 0x4A49D6C2),
    "P3": (0xBFE844CB, 0xBEE751D9),
    "P4": (0x3FC2B000, 0xD4E4EDD7),
}

_SQRT = f"""@precise
double {SQRT}(double x) {{
    uint hx = {HIGH}(x);
    uint lx = {LOW}(x);
    uint ax = hx & 0x7FFFFFFFu;
    if ((ax | lx) == 0u) {{
        return x;
    }}
    if (ax > 0x7FF00000u || (ax == 0x7FF00000u && lx != 0u)) {{
        return x;
    }}
    if ((hx >> 31u) != 0u) {{
        return $NAN;
    }}
    if (ax == 0x7FF00000u) {{
        return x;
    }}
    double v = x;
    int adjust = 0;
    if (ax < 0x00100000u) {{
        v = x * $TWO54;
        adjust = 27;
        ax = {HIGH}(v);
    }}
    uint biased = ax >> 20u;
    uint odd = (biased & 1u) ^ 1u;
    double m = {WITH_HIGH}(v, (ax & 0x000FFFFFu) | ((1023u + odd) << 20u));
    int k = int((biased + 1u - odd) >> 1u) - 512 - adjust;
    double y = 0.75 + 0.3125 * m;
    y = 0.5 * (y + m / y);
    y = 0.5 * (y + m / y);
    y = 0.5 * (y + m / y);
    y = 0.5 * (y + m / y);
    if (y < 1.0) {{
        y = 1.0;
    }}
    if (y > 2.0) {{
        y = 2.0;
    }}
    double split = $SPLIT * y;
    double yh = split - (split - y);
    double yl = y - yh;
    double p = y * y;
    double e = ((yh * yh - p) + 2.0 * yh * yl) + yl * yl;
    double r = (m - p) - e;
    double bound = y * $TWO_M52;
    if (r > bound) {{
        y = y + $TWO_M52;
    }} else if (r <= -bound) {{
        y = y - $TWO_M52;
    }}
    return {SCALE}(y, k);
}}"""


_CBRT = f"""@source_license(fdlibm)
@precise
double {CBRT}(double x) {{
    uint hx = {HIGH}(x);
    uint sign = hx & 0x80000000u;
    uint ax = hx & 0x7FFFFFFFu;
    if (ax >= 0x7FF00000u || (ax | {LOW}(x)) == 0u) {{
        return x;
    }}
    uint third = ax / 3u + 715094163u;
    if (ax < 0x00100000u) {{
        third = ({HIGH}(x * $TWO54) & 0x7FFFFFFFu) / 3u + 696219795u;
    }}
    double t = {BITS}(sign | third, 0u);
    double r = (t * t) * (t / x);
    t = t * (($P0 + r * ($P1 + r * $P2)) + ((r * r) * r) * ($P3 + r * $P4));
    uint low = {LOW}(t);
    uint high = {HIGH}(t);
    if (low >= 0x80000000u) {{
        high += 1u;
    }}
    t = {BITS}(high, (low + 0x80000000u) & 0xC0000000u);
    double s = t * t;
    r = x / s;
    double w = t + t;
    r = (r - t) / (w + r);
    return t + t * r;
}}"""

_HYPOT = f"""@precise
double {HYPOT}(double a, double b) {{
    double x = {ABS}(a);
    double y = {ABS}(b);
    if (x == $INFINITY || y == $INFINITY) {{
        return $INFINITY;
    }}
    if (x != x || y != y) {{
        return x + y;
    }}
    if (x < y) {{
        double larger = y;
        y = x;
        x = larger;
    }}
    uint ex = {HIGH}(x) >> 20u;
    uint ey = {HIGH}(y) >> 20u;
    if (y == 0.0 || ex - ey > 64u) {{
        return x + y;
    }}
    double back = 1.0;
    if (ex > 1533u) {{
        back = $TWO700;
        x = x * $TWO_M700;
        y = y * $TWO_M700;
    }} else if (ey < 573u) {{
        back = $TWO_M700;
        x = x * $TWO700;
        y = y * $TWO700;
    }}
    double split = $SPLIT * x;
    double head = split - (split - x);
    double tail = x - head;
    double xx = x * x;
    double low = ((head * head - xx) + 2.0 * head * tail) + tail * tail;
    split = $SPLIT * y;
    head = split - (split - y);
    tail = y - head;
    double yy = y * y;
    low = low + (((head * head - yy) + 2.0 * head * tail) + tail * tail);
    return back * {SQRT}(low + yy + xx);
}}"""


def sources() -> list[tuple[str, str]]:
    """``(name, CrossGL definition)`` of the roots, the square root first."""
    return [
        (name, render(text, _CONSTANTS))
        for name, text in ((SQRT, _SQRT), (CBRT, _CBRT), (HYPOT, _HYPOT))
    ]
