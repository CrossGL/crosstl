"""CUDA's double-precision math functions that CrossGL has no function for, as CUDA source.

:mod:`.math_functions` gives them with its own. Each polynomial interpolates its function at Chebyshev points, computed
with 50 digits; its variable runs from -1 to 1, so that no terms cancel.

- ``erfinv``, ``erfcinv`` and ``normcdfinv`` start from an approximation with six digits and correct it by Halley's method,
  with ``erf`` near the middle and with ``erfc`` in the tails, where ``1 - x`` is exact.
- ``erfcx`` is a polynomial in ``(x - 4) / (x + 4)`` over ``1 + 2x``, and ``2 exp(x * x) - erfcx(-x)`` for negative operands,
  whose exponential is that of a square
  that is exact times that of the rest.
- ``cyl_bessel_i0`` and ``cyl_bessel_i1`` are their power series up to 8, and ``exp(x) / sqrt(x)`` times polynomials in
  ``1 / x`` beyond.
- ``jn`` and ``yn`` use the recurrences of ``jnf`` and ``ynf``, from a higher order.
"""

from __future__ import annotations

import math

__all__ = ["DOUBLE_FUNCTIONS"]

# Piece -> the coefficients of its polynomial in t, the constant term first; t runs from -1 to 1 over the piece.
_FITS = {
    "inv": [
        0.9174083670522701,
        0.03356645542345355,
        0.002613912058178697,
        0.0002561602317164873,
        2.743640926540434e-05,
    ],
    "tail": [
        0.8730840418978416,
        -0.2161625648679453,
        -0.0942118060570283,
        0.0008745328328441156,
        0.006599615281972303,
        0.0031193815195209333,
        -5.7608825343879376e-05,
        -0.0003916954736784336,
        -0.00034539052497164954,
        0.0001883834506237722,
    ],
    "erfcx": [
        1.2329951186255526,
        -0.1396211168405625,
        0.01537965210261959,
        0.0680970542546913,
        -0.1010390660362999,
        0.0937328349984105,
        -0.06633036581219905,
        0.03716751553632399,
        -0.01619773405968329,
        0.0050319699895242515,
        -0.000757773262030915,
        -0.00019925676026410458,
        0.00015062149237837335,
        -2.43989944557621e-05,
        -1.1221292615314274e-05,
        5.709314113532492e-06,
        2.9198219084548256e-07,
        -8.25078338681245e-07,
        7.74606863568198e-08,
        1.1025271999000152e-07,
        -2.05545313698593e-08,
        -1.4806988146925795e-08,
        3.1672611119361695e-09,
        1.825695118953907e-09,
        -2.655726616312575e-10,
        -1.4311318470928162e-10,
    ],
    "i0a": [
        0.40308256236273826,
        0.0025195123378995354,
        7.842309611462439e-05,
        5.118764668723405e-06,
        5.810187498607881e-07,
        1.1052268123981238e-07,
        3.132001575886273e-08,
        7.675232304322324e-09,
        -1.6642827041924617e-09,
        -3.0007958340918123e-09,
        -8.137500184368303e-10,
        5.972991831421232e-10,
        3.214045939423653e-10,
        -1.4637280107901616e-10,
        -8.759936306011885e-11,
        4.485786096430865e-11,
        1.781344795158567e-11,
        -1.1728052214516507e-11,
        -1.97240308818958e-12,
        1.619684804763985e-12,
    ],
    "i0b": [
        0.39978134084271216,
        0.0008471336818647322,
        8.219624680160166e-06,
        1.5035693436637372e-07,
        4.118108736589658e-09,
        1.520097903130856e-10,
        7.122105631508033e-12,
        4.0761067176222556e-13,
        2.8264893338320654e-14,
        2.2574161041882884e-15,
    ],
    "i1a": [
        0.3867826867108868,
        -0.0072378973950144344,
        -0.00012483146197682363,
        -6.819045730716309e-06,
        -7.06659303956173e-07,
        -1.2688104908341017e-07,
        -3.488151602503355e-08,
        -8.645526099390627e-09,
        1.565300826440968e-09,
        3.155598436922252e-09,
        9.111494747321176e-10,
        -6.031419252204217e-10,
        -3.4692335636872773e-10,
        1.4508516092296093e-10,
        9.384937482045503e-11,
        -4.4693531756448404e-11,
        -1.9130091050931304e-11,
        1.17963795288361e-11,
        2.1308693971774076e-12,
        -1.639851576924756e-12,
    ],
    "i1b": [
        0.39643571077432516,
        -0.002519948716058239,
        -1.3582707064147666e-05,
        -2.0869063576496305e-07,
        -5.248778969779412e-09,
        -1.841623541639651e-10,
        -8.342603314349466e-12,
        -4.661188605191096e-13,
        -3.1729571703223676e-14,
        -2.4987268844252273e-15,
    ],
}


def _horner(piece):
    """The polynomial of ``piece`` in ``t``."""
    coefficients = _FITS[piece]
    text = repr(coefficients[-1])
    for coefficient in reversed(coefficients[:-1]):
        text = f"({text} * t + {coefficient!r})".replace("+ -", "- ")
    return text


def _series(order):
    """The power series of the modified Bessel function of ``order`` in ``z``, a quarter of the square of its operand."""
    terms = [1.0 / (math.factorial(k) * math.factorial(k + order)) for k in range(24)]
    text = repr(terms[-1])
    for term in reversed(terms[:-1]):
        text = f"({text} * z + {term!r})"
    return f"0.5 * ax * {text}" if order else text


def _modified_bessel(order):
    sign = "x < 0.0 ? -r : r" if order else "r"
    exceptional = "isinf(ax) || ax == 0.0" if order else "isinf(ax)"
    return (
        f"if (isnan(x)) return x; double ax = fabs(x); if ({exceptional}) return "
        f"{'x' if order else 'ax'}; double r; if (ax <= 8.0) {{ double z = ax * ax * 0.25; "
        f"r = {_series(order)}; }} else {{ if (ax <= 30.0) {{ double t = (1.0 / ax - {_CENTRE!r}) * {_SCALE!r}; "
        f"r = {_horner(f'i{order}a')}; }} else {{ double t = 60.0 / ax - 1.0; r = {_horner(f'i{order}b')}; }} "
        "r = r / sqrt(ax); if (ax > 700.0) { double half = exp(0.5 * ax); r = r * half * half; } else r = r * exp(ax); } "
        f"return {sign};"
    )


_CENTRE = (1 / 30 + 1 / 8) / 2
_SCALE = 2 / (1 / 8 - 1 / 30)
_ROOT_PI_HALF = "0.886226925452758"
# Name -> result, parameters and body. The two with underscores are the halves of the inverse error functions.
DOUBLE_FUNCTIONS = {
    "__erfinv_middle": (
        "double",
        "double x",
        f"double t = x * x * 8.0 - 1.0; double y = x * {_horner('inv')}; "
        f"double u = (erf(y) - x) * exp(y * y) * {_ROOT_PI_HALF}; return y - u / (1.0 + y * u);",
    ),
    "__erfcinv_tail": (
        "double",
        "double p",
        "double s = sqrt(-log(p)); double t = (1.0 / (1.0 + s) - 0.2904) * 3.915426781519186; "
        f"double y = s * {_horner('tail')}; for (int i = 0; i < 2; i++) {{ "
        f"double u = y > 26.0 ? (erfc(y) / p - 1.0) * (1.0 - 0.5 / (y * y)) / (2.0 * y) : (erfc(y) - p) * exp(y * y) * {_ROOT_PI_HALF}; "
        "y = y + u / (1.0 - y * u); } return y;",
    ),
    "erfinv": (
        "double",
        "double x",
        "double ax = fabs(x); if (!(ax < 1.0)) return ax == 1.0 ? (x < 0.0 ? -INFINITY : INFINITY) : NAN; "
        "if (ax <= 0.5) return __erfinv_middle(x); double r = __erfcinv_tail(1.0 - ax); return x < 0.0 ? -r : r;",
    ),
    "erfcinv": (
        "double",
        "double y",
        "if (!(y > 0.0 && y < 2.0)) return y == 0.0 ? INFINITY : (y == 2.0 ? -INFINITY : NAN); "
        "if (y < 0.5 || y > 1.5) { bool right = y > 1.5; "
        "double r = __erfcinv_tail(right ? 2.0 - y : y); return right ? -r : r; } "
        "return __erfinv_middle(1.0 - y);",
    ),
    "normcdfinv": (
        "double",
        "double p",
        "return -1.4142135623730951 * erfcinv(2.0 * p);",
    ),
    "erfcx": (
        "double",
        "double x",
        "double ax = fabs(x); double r; if (isinf(ax)) r = 0.0; else if (ax > 1e10) r = 0.5641895835477563 / ax; "
        f"else {{ double t = (ax - 4.0) / (ax + 4.0); r = {_horner('erfcx')} / (1.0 + 2.0 * ax); }} "
        "if (x < 0.0) { if (x < -26.7) return INFINITY; double h = floor(x * 16.0) * 0.0625; "
        "r = 2.0 * (exp(h * h) * exp((x + h) * (x - h))) - r; } return r;",
    ),
    "cyl_bessel_i0": ("double", "double x", _modified_bessel(0)),
    "cyl_bessel_i1": ("double", "double x", _modified_bessel(1)),
}
