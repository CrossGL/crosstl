"""Binary64 ``sin``, ``cos`` and ``tan`` in binary64 arithmetic over the whole domain: fdlibm's k_sin.c, k_cos.c,
k_tan.c, e_rem_pio2.c and k_rem_pio2.c.

GLSL declares ``sin``, ``cos`` and ``tan`` for ``genFType`` only (GLSL 4.60 section 8.1), GLSL.std.450 ``Sin``,
``Cos`` and ``Tan`` take 16- and 32-bit operands, and HLSL's take ``float``. CUDA, HIP and OpenCL C bound their
binary64 versions over the whole domain (CUDA: two ulps), so these helpers reduce any finite argument exactly enough:

* ``|x| <= pi/4`` (high word at most 0x3FE921FB): the kernels directly.
* ``|x| <= 2^19 pi/2``: ``n = round(x * 2/pi)`` and ``x - n pi/2`` with ``pi/2`` in three parts of 33 bits and their
  tails (e_rem_pio2.c's medium case). The second and third parts are applied when the exponent of the result shows
  a cancellation of more than 16 or 49 bits, as fdlibm does; its shortcut table that skips the test is left out.
* larger finite ``x``: Payne-Hanek reduction in binary64 (k_rem_pio2.c with ``prec = 2``). ``|x| = 2^e0 (x0 + x1 2^-24
  + x2 2^-48)`` with 24-bit integers ``x0``, ``x1``, ``x2``; the products with the 24-bit chunks of ``2/pi`` are exact,
  and so are their column sums. fdlibm starts with five columns and recomputes with more when the leading ones cancel;
  these helpers always take nine, which covers the longest run of equal leading bits of ``x * 2/pi mod 1`` any binary64
  ``x`` has (about 61, at ``6381956970095103 * 2^797``) and leaves no recomputation. The chunks of the fraction are
  normalised to a fixed top position: leading zero chunks add nothing to the column sums of ``pi/2`` times them.
* the kernels evaluate the reduced argument ``y0 + y1`` (``|y0| <= pi/4``) with fdlibm's polynomials: degree 13 for
  the sine, 14 for the cosine and an odd degree-27 polynomial for the tangent, which switches to ``tan(pi/4 - x)``
  from 0.6744 and computes the cotangent of odd quadrants as ``-1 / (x + r)`` with a corrected quotient.

Infinities and NaN give NaN, ``sin(+-0) = +-0``, ``tan(+-0) = +-0`` and ``cos(+-0) = 1`` (C99 Annex F.9.1). fdlibm
documents each function within one ulp; ``tests/conformance/libm64_accuracy.py`` measures the CrossGL text below.
The algorithms and coefficients are those of fdlibm 5.3 (the notice is in :mod:`crosstl.translator.source_licenses`).
"""

from __future__ import annotations

from .bits import ABS, BITS, HIGH, LOW, PREFIX, WITH_LOW, render

__all__ = [
    "BESSEL_PHASE",
    "COS",
    "SIN",
    "TAN",
    "TWO_OVER_PI",
    "PIO2_CHUNKS",
    "sources",
]

BESSEL_PHASE = PREFIX + "bessel_phase"
SIN = PREFIX + "sin"
COS = PREFIX + "cos"
TAN = PREFIX + "tan"
_KSIN = PREFIX + "ksin"
_KCOS = PREFIX + "kcos"
_KTAN = PREFIX + "ktan"
_REM_PIO2 = PREFIX + "rem_pio2"
_REM_PIO2_LARGE = PREFIX + "rem_pio2_large"
_TWO_OVER_PI_CHUNK = PREFIX + "two_over_pi"

# 2/pi in 24-bit chunks: 2/pi = sum(TWO_OVER_PI[i] * 2^(-24 (i + 1))), fdlibm's two_over_pi (k_rem_pio2.c's ipio2).
# tests/test_translator/test_libm_binary64.py recomputes it from pi.
TWO_OVER_PI = (
    0xA2F983, 0x6E4E44, 0x1529FC, 0x2757D1, 0xF534DD, 0xC0DB62,
    0x95993C, 0x439041, 0xFE5163, 0xABDEBB, 0xC561B7, 0x246E3A,
    0x424DD2, 0xE00649, 0x2EEA09, 0xD1921C, 0xFE1DEB, 0x1CB129,
    0xA73EE8, 0x8235F5, 0x2EBB44, 0x84E99C, 0x7026B4, 0x5F7E41,
    0x3991D6, 0x398353, 0x39F49C, 0x845F8B, 0xBDF928, 0x3B1FF8,
    0x97FFDE, 0x05980F, 0xEF2F11, 0x8B5A0A, 0x6D1F6D, 0x367ECF,
    0x27CB09, 0xB74F46, 0x3F669E, 0x5FEA2D, 0x7527BA, 0xC7EBE5,
    0xF17B3D, 0x0739F7, 0x8A5292, 0xEA6BFB, 0x5FB11F, 0x8D5D08,
    0x560330, 0x46FC7B, 0x6BABF0, 0xCFBC20, 0x9AF436, 0x1DA9E3,
    0x91615E, 0xE61B08, 0x659985, 0x5F14A0, 0x68408D, 0xFFD880,
    0x4D7327, 0x310606, 0x1556CA, 0x73A8C9, 0x60E27B, 0xC08C6B,
)  # fmt: skip

# pi/2 in chunks of 24 significant bits (k_rem_pio2.c's PIo2), as binary64 words.
PIO2_CHUNKS = (
    (0x3FF921FB, 0x40000000),
    (0x3E74442D, 0x00000000),
    (0x3CF84698, 0x80000000),
    (0x3B78CC51, 0x60000000),
    (0x39F01B83, 0x80000000),
)

_CONSTANTS = {
    # k_sin.c
    "S1": (0xBFC55555, 0x55555549),
    "S2": (0x3F811111, 0x1110F8A6),
    "S3": (0xBF2A01A0, 0x19C161D5),
    "S4": (0x3EC71DE3, 0x57B1FE7D),
    "S5": (0xBE5AE5E6, 0x8A2B9CEB),
    "S6": (0x3DE5D93A, 0x5ACFD57C),
    # k_cos.c
    "C1": (0x3FA55555, 0x5555554C),
    "C2": (0xBF56C16C, 0x16C15177),
    "C3": (0x3EFA01A0, 0x19CB1590),
    "C4": (0xBE927E4F, 0x809C52AD),
    "C5": (0x3E21EE9E, 0xBDB4B1C4),
    "C6": (0xBDA8FAE9, 0xBE8838D4),
    # k_tan.c
    "T0": (0x3FD55555, 0x55555563),
    "T1": (0x3FC11111, 0x1110FE7A),
    "T2": (0x3FABA1BA, 0x1BB341FE),
    "T3": (0x3F9664F4, 0x8406D637),
    "T4": (0x3F8226E3, 0xE96E8493),
    "T5": (0x3F6D6D22, 0xC9560328),
    "T6": (0x3F57DBC8, 0xFEE08315),
    "T7": (0x3F4344D8, 0xF2F26501),
    "T8": (0x3F3026F7, 0x1A8D1068),
    "T9": (0x3F147E88, 0xA03792A6),
    "T10": (0x3F12B80F, 0x32F0A7E9),
    "T11": (0xBEF375CB, 0xDB605373),
    "T12": (0x3EFB2A70, 0x74BF7AD4),
    "PIO4": (0x3FE921FB, 0x54442D18),
    "PIO4LO": (0x3C81A626, 0x33145C07),
    # e_rem_pio2.c
    "INVPIO2": (0x3FE45F30, 0x6DC9C883),
    "PIO2_1": (0x3FF921FB, 0x54400000),
    "PIO2_1T": (0x3DD0B461, 0x1A626331),
    "PIO2_2": (0x3DD0B461, 0x1A600000),
    "PIO2_2T": (0x3BA3198A, 0x2E037073),
    "PIO2_3": (0x3BA3198A, 0x2E000000),
    "PIO2_3T": (0x397B839A, 0x252049C1),
    # 2^24, 2^-24 and 2^52, written as words so that no generator rounds them through binary32 text.
    "TWO24": (0x41700000, 0),
    "TWON24": (0x3E700000, 0),
    "TWO52": (0x43300000, 0),
}
_CONSTANTS.update({f"PIO2_{k}C": words for k, words in enumerate(PIO2_CHUNKS)})

# Columns of x * 2/pi the large reduction computes (fdlibm's jz without recomputation), and the chunks of the
# fraction after the top one is split (indices 0 .. _CHUNKS - 1, the last the most significant).
_COLUMNS = 8
_CHUNKS = _COLUMNS + 2
_PIO2_TERMS = len(PIO2_CHUNKS)


def _chunk_lookup():
    """Return four consecutive 24-bit chunks per lookup, including two leading zeros."""
    # The first product at jv uses the two preceding chunks. Pad on the
    # left so it starts at index jv even when the exponent gives jv = 0.
    chunks = (0, 0, *TWO_OVER_PI)

    def search(low, high, indent):
        pad = " " * indent
        if high - low == 1:
            offset = 4 * low
            words = ", ".join(f"0x{word:06X}u" for word in chunks[offset : offset + 4])
            return [f"{pad}return uvec4({words});"]
        middle = (low + high) // 2
        return (
            [f"{pad}if (index < {middle}) {{"]
            + search(low, middle, indent + 4)
            + [f"{pad}}}"]
            + search(middle, high, indent)
        )

    lines = [
        f"uvec4 {_TWO_OVER_PI_CHUNK}(int index) {{",
        *search(0, len(chunks) // 4, 4),
        "}",
    ]
    return "\n".join(lines)


_KSIN_SOURCE = f"""@source_license(fdlibm)
@precise
double {_KSIN}(double x, double y, int iy) {{
    if (({HIGH}(x) & 0x7FFFFFFFu) < 0x3E400000u) {{
        return x;
    }}
    double z = x * x;
    double v = z * x;
    double r = $S2 + z * ($S3 + z * ($S4 + z * ($S5 + z * $S6)));
    if (iy == 0) {{
        return x + v * ($S1 + z * r);
    }}
    return x - ((z * (0.5 * y - v * r) - y) - v * $S1);
}}"""

_KCOS_SOURCE = f"""@source_license(fdlibm)
@precise
double {_KCOS}(double x, double y) {{
    uint ix = {HIGH}(x) & 0x7FFFFFFFu;
    if (ix < 0x3E400000u) {{
        return 1.0;
    }}
    double z = x * x;
    double r = z * ($C1 + z * ($C2 + z * ($C3 + z * ($C4 + z * ($C5 + z * $C6)))));
    if (ix < 0x3FD33333u) {{
        return 1.0 - (0.5 * z - (z * r - x * y));
    }}
    double qx = 0.28125;
    if (ix <= 0x3FE90000u) {{
        qx = {BITS}(ix - 0x00200000u, 0u);
    }}
    double hz = 0.5 * z - qx;
    double a = 1.0 - qx;
    return a - (hz - (z * r - x * y));
}}"""

# iy is 1 for tan(x + y) and -1 for -1 / tan(x + y).
_KTAN_SOURCE = f"""@source_license(fdlibm)
@precise
double {_KTAN}(double x, double y, int iy) {{
    uint hx = {HIGH}(x);
    uint ix = hx & 0x7FFFFFFFu;
    if (ix < 0x3E300000u) {{
        if ((ix | {LOW}(x)) == 0u && iy == -1) {{
            return 1.0 / {ABS}(x);
        }}
        if (iy == 1) {{
            return x;
        }}
        double w0 = x + y;
        double z0 = {WITH_LOW}(w0, 0u);
        double v0 = y - (z0 - x);
        double a0 = -1.0 / w0;
        double t0 = {WITH_LOW}(a0, 0u);
        double s0 = 1.0 + t0 * z0;
        return t0 + a0 * (s0 + t0 * v0);
    }}
    double xr = x;
    double yr = y;
    bool big = ix >= 0x3FE59428u;
    if (big) {{
        if ((hx >> 31u) == 1u) {{
            xr = -x;
            yr = -y;
        }}
        double zb = $PIO4 - xr;
        double wb = $PIO4LO - yr;
        xr = zb + wb;
        yr = 0.0;
    }}
    double z = xr * xr;
    double w = z * z;
    double r = $T1 + w * ($T3 + w * ($T5 + w * ($T7 + w * ($T9 + w * $T11))));
    double v = z * ($T2 + w * ($T4 + w * ($T6 + w * ($T8 + w * ($T10 + w * $T12)))));
    double s = z * xr;
    r = yr + z * (s * (r + v) + yr);
    r = r + $T0 * s;
    w = xr + r;
    if (big) {{
        double vb = double(iy);
        double sign = (hx >> 31u) == 1u ? -1.0 : 1.0;
        return sign * (vb - 2.0 * (xr - (w * w / (w + vb) - r)));
    }}
    if (iy == 1) {{
        return w;
    }}
    double zs = {WITH_LOW}(w, 0u);
    double vs = r - (zs - xr);
    double a = -1.0 / w;
    double t = {WITH_LOW}(a, 0u);
    double ss = 1.0 + t * zs;
    return t + a * (ss + t * vs);
}}"""


def _power_of_two(exponent):
    """The CrossGL expression of 2^exponent for an ``int`` expression between -1022 and 1023."""
    return f"{BITS}(uint({exponent} + 1023) << 20u, 0u)"


def _chunk_loads(scalar_type):
    """Load the same digits of 2/pi for binary64 and integer products."""
    # Read eleven consecutive chunks. A window starting at the last word
    # of a block can span four blocks. Choose its alignment using only
    # scalar selectors so no target needs a dynamically indexed table.
    lines = [
        "    int chunkBlock = int(uint(jv) >> 2u);",
        "    bool firstPair = (uint(jv) & 2u) == 0u;",
        "    bool evenChunk = (uint(jv) & 1u) == 0u;",
    ]
    for i in range(4):
        lines.append(f"    uvec4 words{i} = {_TWO_OVER_PI_CHUNK}(chunkBlock + {i});")
    words = [f"words{i}.{lane}" for i in range(4) for lane in "xyzw"]
    for m in range(_COLUMNS + 3):
        a, b, c, d = words[m : m + 4]
        lines.append(
            f"    {scalar_type} g{m} = {scalar_type}(firstPair ? (evenChunk ? {a} : {b}) : (evenChunk ? {c} : {d}));"
        )
    return lines


def _large_reduction():
    """k_rem_pio2.c for ``prec = 2`` and three 24-bit chunks of ``x``, unrolled over fixed column counts."""
    columns, chunks = _COLUMNS, _CHUNKS
    top = columns - 1
    lines = [
        "@source_license(fdlibm)",
        "@precise",
        f"dvec3 {_REM_PIO2_LARGE}(double x) {{",
        f"    uint hx = {HIGH}(x);",
        "    uint ix = hx & 0x7FFFFFFFu;",
        "    int e0 = int(ix >> 20u) - 1046;",
        # |x| = 2^e0 z with z in [2^23, 2^24), split into 24-bit integers.
        f"    double z = {BITS}((ix & 0x000FFFFFu) | 0x41600000u, {LOW}(x));",
        "    double x0 = double(int(z));",
        "    z = (z - x0) * $TWO24;",
        "    double x1 = double(int(z));",
        "    double x2 = (z - x1) * $TWO24;",
        # Skip whole 24-bit chunks. In this branch e0 - 3 is in [1, 997],
        # so the integer quotient is exactly the old truncated quotient.
        "    int jv = e0 > 3 ? int(uint(e0 - 3) / 24u) : 0;",
        "    int q0 = e0 - int(24u * uint(jv + 1));",
    ]
    lines.extend(_chunk_loads("double"))
    # column{i} = x0 two_over_pi[jv + i] + x1 two_over_pi[jv + i - 1] + x2 two_over_pi[jv + i - 2], exact.
    for i in range(columns + 1):
        lines.append(
            f"    double column{i} = x0 * g{i + 2} + x1 * g{i + 1} + x2 * g{i};"
        )
    # Distill the columns into 24-bit chunks iq0 (least significant) .. iq{top}, carrying upwards.
    lines.append(f"    double zq = column{columns};")
    for k in range(columns):
        lines += [
            f"    double fw{k} = double(int(zq * $TWON24));",
            f"    uint iq{k} = uint(int(zq - $TWO24 * fw{k}));",
            f"    zq = column{columns - 1 - k} + fw{k};",
        ]
    lines += [
        # The integer part of the top column, mod 8, is the quadrant; zq keeps its fraction.
        f"    zq = zq * {_power_of_two('q0')};",
        "    double eighth = zq * 0.125;",
        "    double whole = (eighth + $TWO52) - $TWO52;",
        "    if (whole > eighth) {",
        "        whole = whole - 1.0;",
        "    }",
        "    zq = zq - 8.0 * whole;",
        "    int n = int(zq);",
        "    zq = zq - double(n);",
        "    uint ih = 0u;",
        "    if (q0 > 0) {",
        "        uint shift = uint(24 - q0);",
        f"        uint carried = iq{top} >> shift;",
        "        n = n + int(carried);",
        f"        iq{top} = iq{top} - (carried << shift);",
        f"        ih = iq{top} >> (shift - 1u);",
        "    } else if (q0 == 0) {",
        f"        ih = iq{top} >> 23u;",
        "    } else if (zq >= 0.5) {",
        "        ih = 2u;",
        "    }",
        # A fraction of a half or more: the next quadrant, and the fraction becomes 1 - fraction.
        "    if (ih > 0u) {",
        "        n = n + 1;",
        "        uint carry = 0u;",
    ]
    for k in range(columns):
        lines += [
            "        if (carry == 0u) {",
            f"            if (iq{k} != 0u) {{",
            "                carry = 1u;",
            f"                iq{k} = 0x1000000u - iq{k};",
            "            }",
            "        } else {",
            f"            iq{k} = 0xFFFFFFu - iq{k};",
            "        }",
        ]
    lines += [
        "        if (q0 == 1) {",
        f"            iq{top} = iq{top} & 0x7FFFFFu;",
        "        } else if (q0 == 2) {",
        f"            iq{top} = iq{top} & 0x3FFFFFu;",
        "        }",
        "        if (ih == 2u) {",
        "            zq = 1.0 - zq;",
        "            if (carry != 0u) {",
        f"                zq = zq - {_power_of_two('q0')};",
        "            }",
        "        }",
        "    }",
        # The fraction's chunks above iq{top}: none when zq is 0, else one or two (zq 2^-q0 below 2^48). Either way
        # the most significant chunk, iq{chunks - 1}, weighs 2^(q0 + 24).
        f"    uint iq{columns} = 0u;",
        f"    uint iq{columns + 1} = 0u;",
        "    if (zq != 0.0) {",
        f"        double above = zq * {_power_of_two('-q0')};",
        "        if (above >= $TWO24) {",
        "            double high = double(int(above * $TWON24));",
        f"            iq{columns} = uint(int(above - $TWO24 * high));",
        f"            iq{columns + 1} = uint(int(high));",
        "        } else {",
        f"            iq{columns} = uint(int(above));",
        "        }",
        "    }",
        f"    double weight = {_power_of_two('q0 + 24')};",
    ]
    for i in reversed(range(chunks)):
        lines.append(f"    double c{i} = weight * double(iq{i});")
        if i:
            lines.append("    weight = weight * $TWON24;")
    # fq{m}: the column of weight 2^(q0 + 24 - 24 m) of pi/2 times the fraction.
    for m in range(chunks):
        terms = [
            f"$PIO2_{k}C * c{chunks - 1 - m + k}"
            for k in range(min(_PIO2_TERMS - 1, m) + 1)
        ]
        lines.append(f"    double fq{m} = {' + '.join(terms)};")
    lines.append("    double sum = 0.0;")
    for m in reversed(range(chunks)):
        lines.append(f"    sum = sum + fq{m};")
    lines += ["    double y0 = ih == 0u ? sum : -sum;", "    sum = fq0 - sum;"]
    for m in range(1, chunks):
        lines.append(f"    sum = sum + fq{m};")
    lines += [
        "    double y1 = ih == 0u ? sum : -sum;",
        "    uint quadrant = uint(n) & 3u;",
        "    if ((hx >> 31u) == 1u) {",
        "        return dvec3(-y0, -y1, double((0u - quadrant) & 3u));",
        "    }",
        "    return dvec3(y0, y1, double(quadrant));",
        "}",
    ]
    return "\n".join(lines)


# x - n pi/2 = y0 + y1 and n mod 4, for finite |x| > pi/4; dvec3(y0, y1, n mod 4).
_REM_PIO2_SOURCE = f"""@source_license(fdlibm)
@precise
dvec3 {_REM_PIO2}(double x) {{
    uint hx = {HIGH}(x);
    uint ix = hx & 0x7FFFFFFFu;
    if (ix > 0x413921FBu) {{
        return {_REM_PIO2_LARGE}(x);
    }}
    double t = {ABS}(x);
    int n = int(t * $INVPIO2 + 0.5);
    double fn = double(n);
    double r = t - fn * $PIO2_1;
    double w = fn * $PIO2_1T;
    double y0 = r - w;
    int j = int(ix >> 20u);
    int i = j - int(({HIGH}(y0) >> 20u) & 0x7FFu);
    if (i > 16) {{
        double t2 = r;
        w = fn * $PIO2_2;
        r = t2 - w;
        w = fn * $PIO2_2T - ((t2 - r) - w);
        y0 = r - w;
        i = j - int(({HIGH}(y0) >> 20u) & 0x7FFu);
        if (i > 49) {{
            double t3 = r;
            w = fn * $PIO2_3;
            r = t3 - w;
            w = fn * $PIO2_3T - ((t3 - r) - w);
            y0 = r - w;
        }}
    }}
    double y1 = (r - y0) - w;
    uint quadrant = uint(n) & 3u;
    if ((hx >> 31u) == 1u) {{
        return dvec3(-y0, -y1, double((0u - quadrant) & 3u));
    }}
    return dvec3(y0, y1, double(quadrant));
}}"""

# Only the Bessel asymptotic forms call this, with finite x >= 2.
# They also need cos(2*x) separately to recover a cancelling sum.
_BESSEL_PHASE_SOURCE = f"""@source_license(fdlibm)
@precise
dvec2 {BESSEL_PHASE}(double x) {{
    dvec3 y = {_REM_PIO2}(x);
    uint n = uint(int(y.z));
    double s = {_KSIN}(y.x, y.y, 1);
    double c = {_KCOS}(y.x, y.y);
    if (n == 0u) {{
        return dvec2(s, c);
    }}
    if (n == 1u) {{
        return dvec2(c, -s);
    }}
    if (n == 2u) {{
        return dvec2(-s, -c);
    }}
    return dvec2(-c, s);
}}"""

_SIN_SOURCE = f"""@source_license(fdlibm)
@precise
double {SIN}(double x) {{
    uint ix = {HIGH}(x) & 0x7FFFFFFFu;
    if (ix <= 0x3FE921FBu) {{
        return {_KSIN}(x, 0.0, 0);
    }}
    if (ix >= 0x7FF00000u) {{
        return x - x;
    }}
    dvec3 y = {_REM_PIO2}(x);
    uint n = uint(int(y.z));
    if (n == 0u) {{
        return {_KSIN}(y.x, y.y, 1);
    }}
    if (n == 1u) {{
        return {_KCOS}(y.x, y.y);
    }}
    if (n == 2u) {{
        return -{_KSIN}(y.x, y.y, 1);
    }}
    return -{_KCOS}(y.x, y.y);
}}"""

_COS_SOURCE = f"""@source_license(fdlibm)
@precise
double {COS}(double x) {{
    uint ix = {HIGH}(x) & 0x7FFFFFFFu;
    if (ix <= 0x3FE921FBu) {{
        return {_KCOS}(x, 0.0);
    }}
    if (ix >= 0x7FF00000u) {{
        return x - x;
    }}
    dvec3 y = {_REM_PIO2}(x);
    uint n = uint(int(y.z));
    if (n == 0u) {{
        return {_KCOS}(y.x, y.y);
    }}
    if (n == 1u) {{
        return -{_KSIN}(y.x, y.y, 1);
    }}
    if (n == 2u) {{
        return -{_KCOS}(y.x, y.y);
    }}
    return {_KSIN}(y.x, y.y, 1);
}}"""

_TAN_SOURCE = f"""@source_license(fdlibm)
@precise
double {TAN}(double x) {{
    uint ix = {HIGH}(x) & 0x7FFFFFFFu;
    if (ix <= 0x3FE921FBu) {{
        return {_KTAN}(x, 0.0, 1);
    }}
    if (ix >= 0x7FF00000u) {{
        return x - x;
    }}
    dvec3 y = {_REM_PIO2}(x);
    uint n = uint(int(y.z));
    return {_KTAN}(y.x, y.y, (n & 1u) == 0u ? 1 : -1);
}}"""


def sources() -> list[tuple[str, str]]:
    """``(name, CrossGL definition)`` of each trigonometric helper and its support functions, in dependency order."""
    return [
        (_TWO_OVER_PI_CHUNK, _chunk_lookup()),
        (_KSIN, render(_KSIN_SOURCE, _CONSTANTS)),
        (_KCOS, render(_KCOS_SOURCE, _CONSTANTS)),
        (_KTAN, render(_KTAN_SOURCE, _CONSTANTS)),
        (_REM_PIO2_LARGE, render(_large_reduction(), _CONSTANTS)),
        (_REM_PIO2, render(_REM_PIO2_SOURCE, _CONSTANTS)),
        (BESSEL_PHASE, _BESSEL_PHASE_SOURCE),
        (SIN, render(_SIN_SOURCE, _CONSTANTS)),
        (COS, render(_COS_SOURCE, _CONSTANTS)),
        (TAN, render(_TAN_SOURCE, _CONSTANTS)),
    ]
