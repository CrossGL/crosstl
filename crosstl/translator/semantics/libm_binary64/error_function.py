"""Binary64 ``erf`` and ``erfc`` in binary64 arithmetic: fdlibm's s_erf.c.

The algorithms and coefficients are those of fdlibm 5.3 (the notice is in :mod:`crosstl.translator.source_licenses`),
with C99 Annex F special values: ``erf(+-0) = +-0``, ``erf(+-inf) = +-1``, ``erfc(-inf) = 2``, ``erfc(+inf) = +0``, and
NaN gives NaN.

* ``|x| < 0.84375``: ``erf(x) = x + x P(x^2) / Q(x^2)``, and ``erfc`` is ``1 - erf``, or ``0.5 - (x - 0.5 + ...)`` from
  1/4 on, which cancels nothing.
* ``0.84375 <= |x| < 1.25``: ``erf(x) = c + P(|x| - 1) / Q(|x| - 1)`` with ``c`` close to ``erf(1)`` and short.
* beyond: ``erfc(x) = exp(-x^2 - 0.5625 + R(1 / x^2) / S(1 / x^2)) / x``. ``z`` is ``x`` with its low word cleared, so
  ``z * z`` is exact, and the exponential is the product of ``exp(-z^2 - 0.5625)`` and
  ``exp((z - x) (z + x) + R / S)``. ``erf`` is ``1 - erfc`` there, and 1 from 6 on.

fdlibm documents both within one ulp; ``tests/conformance/libm64_accuracy.py`` measures the CrossGL text below.
"""

from __future__ import annotations

from .bits import ABS, BITS, HIGH, PREFIX, render
from .exp_log import EXP

__all__ = ["ERF", "ERFC", "sources"]

ERF = PREFIX + "erf"
ERFC = PREFIX + "erfc"
_CENTRE = PREFIX + "erf_centre"
_NEAR_ONE = PREFIX + "erf_near_one"
_TAIL = PREFIX + "erfc_tail"

_CONSTANTS = {
    # First binary64 x with erfc(x) below 2^-1075. Rounding the two
    # exponentials before dividing can otherwise leave one subnormal ulp.
    "ERFC_ZERO": (0x403B39DC, 0x41E48BFD),
    "ERX": (0x3FEB0AC1, 0x60000000),
    "EFX8": (0x3FF06EBA, 0x8214DB69),
    "PP0": (0x3FC06EBA, 0x8214DB68),
    "PP1": (0xBFD4CD7D, 0x691CB913),
    "PP2": (0xBF9D2A51, 0xDBD7194F),
    "PP3": (0xBF77A291, 0x236668E4),
    "PP4": (0xBEF8EAD6, 0x120016AC),
    "QQ1": (0x3FD97779, 0xCDDADC09),
    "QQ2": (0x3FB0A54C, 0x5536CEBA),
    "QQ3": (0x3F74D022, 0xC4D36B0F),
    "QQ4": (0x3F215DC9, 0x221C1A10),
    "QQ5": (0xBED09C43, 0x42A26120),
    "PA0": (0xBF6359B8, 0xBEF77538),
    "PA1": (0x3FDA8D00, 0xAD92B34D),
    "PA2": (0xBFD7D240, 0xFBB8C3F1),
    "PA3": (0x3FD45FCA, 0x805120E4),
    "PA4": (0xBFBC6398, 0x3D3E28EC),
    "PA5": (0x3FA22A36, 0x599795EB),
    "PA6": (0xBF61BF38, 0x0A96073F),
    "QA1": (0x3FBB3E66, 0x18EEE323),
    "QA2": (0x3FE14AF0, 0x92EB6F33),
    "QA3": (0x3FB2635C, 0xD99FE9A7),
    "QA4": (0x3FC02660, 0xE763351F),
    "QA5": (0x3F8BEDC2, 0x6B51DD1C),
    "QA6": (0x3F888B54, 0x5735151D),
    "RA0": (0xBF843412, 0x600D6435),
    "RA1": (0xBFE63416, 0xE4BA7360),
    "RA2": (0xC0251E04, 0x41B0E726),
    "RA3": (0xC04F300A, 0xE4CBA38D),
    "RA4": (0xC0644CB1, 0x84282266),
    "RA5": (0xC067135C, 0xEBCCABB2),
    "RA6": (0xC0545265, 0x57E4D2F2),
    "RA7": (0xC023A0EF, 0xC69AC25C),
    "SA1": (0x4033A6B9, 0xBD707687),
    "SA2": (0x4061350C, 0x526AE721),
    "SA3": (0x407B290D, 0xD58A1A71),
    "SA4": (0x40842B19, 0x21EC2868),
    "SA5": (0x407AD021, 0x57700314),
    "SA6": (0x405B28A3, 0xEE48AE2C),
    "SA7": (0x401A47EF, 0x8E484A93),
    "SA8": (0xBFAEEFF2, 0xEE749A62),
    "RB0": (0xBF843412, 0x39E86F4A),
    "RB1": (0xBFE993BA, 0x70C285DE),
    "RB2": (0xC031C209, 0x555F995A),
    "RB3": (0xC064145D, 0x43C5ED98),
    "RB4": (0xC083EC88, 0x1375F228),
    "RB5": (0xC0900461, 0x6A2E5992),
    "RB6": (0xC07E384E, 0x9BDC383F),
    "SB1": (0x403E568B, 0x261D5190),
    "SB2": (0x40745CAE, 0x221B9F0A),
    "SB3": (0x409802EB, 0x189D5118),
    "SB4": (0x40A8FFB7, 0x688C246A),
    "SB5": (0x40A3F219, 0xCEDF3BE6),
    "SB6": (0x407DA874, 0xE79FE763),
    "SB7": (0xC03670E2, 0x42712D62),
}


def _polynomial(variable, prefix, first, last, start=None):
    """The polynomial with the coefficients ``prefix{first}`` to ``prefix{last}`` in Horner's form."""
    text = f"${prefix}{last}"
    for index in range(last - 1, first - 1, -1):
        text = f"(${prefix}{index} + {variable} * {text})"
    return text if start is None else f"({start} + {variable} * {text})"


# The factor P / Q of x for |x| < 0.84375, and the sum's second part for |x| < 1.25.
_CENTRE_TEXT = f"""@precise
double {_CENTRE}(double x) {{
    double z = x * x;
    double r = {_polynomial("z", "PP", 0, 4)};
    double s = {_polynomial("z", "QQ", 1, 5, "1.0")};
    return r / s;
}}"""

_NEAR_ONE_TEXT = f"""@precise
double {_NEAR_ONE}(double x) {{
    double s = {ABS}(x) - 1.0;
    double p = {_polynomial("s", "PA", 0, 6)};
    double q = {_polynomial("s", "QA", 1, 6, "1.0")};
    return p / q;
}}"""

# erfc(|x|) for 1.25 <= |x| < 28.
_TAIL_TEXT = f"""@precise
double {_TAIL}(double x) {{
    double a = {ABS}(x);
    double s = 1.0 / (a * a);
    double p = 0.0;
    double q = 1.0;
    if ({HIGH}(a) < 0x4006DB6Du) {{
        p = {_polynomial("s", "RA", 0, 7)};
        q = {_polynomial("s", "SA", 1, 8, "1.0")};
    }} else {{
        p = {_polynomial("s", "RB", 0, 6)};
        q = {_polynomial("s", "SB", 1, 7, "1.0")};
    }}
    double z = {BITS}({HIGH}(a), 0u);
    double head = {EXP}(-z * z - 0.5625);
    double rest = {EXP}((z - a) * (z + a) + p / q);
    return head * rest / a;
}}"""

_ERF_TEXT = f"""@source_license(fdlibm)
@precise
double {ERF}(double x) {{
    uint hx = {HIGH}(x);
    uint ax = hx & 0x7FFFFFFFu;
    double sign = (hx >> 31u) != 0u ? -1.0 : 1.0;
    if (ax >= 0x7FF00000u) {{
        return x != x ? x : sign;
    }}
    if (ax < 0x3FEB0000u) {{
        if (ax < 0x3E300000u) {{
            return ax < 0x00800000u ? 0.125 * (8.0 * x + $EFX8 * x) : x + 0.125 * $EFX8 * x;
        }}
        return x + x * {_CENTRE}(x);
    }}
    if (ax < 0x3FF40000u) {{
        return sign * ($ERX + {_NEAR_ONE}(x));
    }}
    if (ax >= 0x40180000u) {{
        return sign;
    }}
    return sign * (1.0 - {_TAIL}(x));
}}"""

# A single tail call also keeps inlining targets from expanding both
# exponentials twice. Handle saturation before evaluating the tail.
_ERFC_TEXT = f"""@source_license(fdlibm)
@precise
double {ERFC}(double x) {{
    uint hx = {HIGH}(x);
    uint ax = hx & 0x7FFFFFFFu;
    bool negative = (hx >> 31u) != 0u;
    if (ax >= 0x7FF00000u) {{
        if (x != x) {{
            return x;
        }}
        return negative ? 2.0 : 0.0;
    }}
    if (ax < 0x3FEB0000u) {{
        if (ax < 0x3C700000u) {{
            return 1.0 - x;
        }}
        double part = x * {_CENTRE}(x);
        if (negative || ax < 0x3FD00000u) {{
            return 1.0 - (x + part);
        }}
        return 0.5 - (part + (x - 0.5));
    }}
    if (ax < 0x3FF40000u) {{
        double near = {_NEAR_ONE}(x);
        return negative ? 1.0 + ($ERX + near) : (1.0 - $ERX) - near;
    }}
    if (negative ? ax < 0x40180000u : x < $ERFC_ZERO) {{
        double tail = {_TAIL}(x);
        return negative ? 2.0 - tail : tail;
    }}
    return negative ? 2.0 : 0.0;
}}"""


def sources() -> list[tuple[str, str]]:
    """``(name, CrossGL definition)`` of the helpers, each after the helpers it calls."""
    return [
        (name, render(text, _CONSTANTS))
        for name, text in (
            (_CENTRE, _CENTRE_TEXT),
            (_NEAR_ONE, _NEAR_ONE_TEXT),
            (_TAIL, _TAIL_TEXT),
            (ERF, _ERF_TEXT),
            (ERFC, _ERFC_TEXT),
        )
    ]
