"""CrossGL definitions of the C math functions that no shading language has, in binary32.

``cbrt``, ``expm1``, ``log1p``, ``erf``, ``erfc``, ``lgamma``, ``tgamma``, ``hypot``, ``remainder``, ``remquo``,
``sincospi`` and ``tanpi`` come from CUDA, HIP, OpenCL C and Mojo, and the functions of a multiple of pi from OpenCL C
and (``tanpi``, ``sinpi`` and ``cospi``) MSL. :mod:`.builtin_definitions` adds a definition where the target has no such function, and marks it
``precise`` where the target has a form of that.

The definitions compute in binary32 with the operations every target rounds alike, and use the target's own ``sqrt``
and ``log`` only. The polynomials are Lawson minimax fits of the binary64 functions rounded to binary32. Measured on
Mesa's CPU driver over 500,000 random operands each, the largest errors in units in the last place are: ``cbrt`` 1,
``expm1`` 2, ``log1p`` 1 (3 where a compiler may reorder), ``erf`` 2, ``erfc`` 6, ``tgamma`` 10, ``lgamma`` 4 for
positive operands, ``hypot`` 2, ``remainder`` 0, ``tanpi`` 5, ``asinpi`` 4, ``sinpi``, ``cospi``, ``acospi``,
``atanpi`` and ``atan2pi`` 3. OpenCL C 3.0 section 7.4 allows more for each.

- ``cbrt`` divides the exponent by three in the bits and takes two Halley steps. Below 2^-102 even a normal
  operand can lose the difference between the cubed estimate and the input when a device flushes subnormal
  results. Scale by 2^48 to keep the difference normal, then undo the factor of 2^16 on the root. For a
  subnormal input, set the exponent to -78 and subtract 2^-78. The exact difference is the significand
  times 2^-101, without an integer-to-float conversion.
- ``hypot`` scales the operands by a power of two to preserve both significant squares. In the tiny
  range, scaling by 2^96 raises the smallest positive square to 2^-106. To restore a subnormal result,
  add 2^-30 so that one ulp equals a scaled subnormal step, then remove the exponent bits. Scale until
  the larger operand reaches 2^-48. Above that, dropping a subnormal square (less than 2^-126) changes
  the sum by less than 2^-30 relative to the larger square.
- ``expm1`` and the exponential in ``erfc`` reduce ``x = k ln 2 + r`` with ``ln 2`` in two parts. ``log1p`` keeps
  the rounding error of ``1 + x``.
- ``erfc`` is ``exp(-x * x)`` times a polynomial over ``1 + 2x``. The exponentials of an exact and a small part of
  ``x * x`` are multiplied, so that no compiler can add the parts first. ``erf`` is a polynomial near zero and
  ``1 - erfc`` elsewhere.
- ``tgamma`` reduces to the interval from 1 to 2 by the recurrence, whose steps are exact and whose products round
  once each. ``lgamma`` has a polynomial at each of its zeros 1 and 2, Stirling's series from 8 on and the reflection
  below zero; there it is accurate in absolute terms near its other zeros, as C's own implementations are.
- ``remainder`` divides the significands bit by bit, so it is exact, with the quotient rounded to even at a tie. ``remquo``
  also gives the sign and the low seven bits of that quotient, as OpenCL C asks.
- ``asinpi``, ``acospi``, ``atanpi`` and ``atan2pi`` multiply by ``1 / pi`` in two parts.
- ``tanpi``, ``sinpi`` and ``cospi`` reduce exactly, so the zeros and infinities at integers and half-integers are
  exact and have the signs C23 gives them.
- A NaN is found in the bits, because a WGSL compiler may assume that ``x != x`` is false.
"""

from __future__ import annotations

__all__ = ["CORE_FUNCTIONS", "SPECIAL_FUNCTIONS"]


def _scale_small_magnitude(bits, shift):
    """Scale a small unsigned binary32 magnitude by 2^shift without denormal arithmetic.

    Increment a normal exponent directly. For a subnormal, put its fraction into a normal
    number with unbiased exponent shift - 126 and subtract the implicit leading one.
    """
    unit = f"0x{(shift + 1) << 23:08X}u"
    return f"""{bits} < 0x00800000u
            ? uintBitsToFloat({bits} | {unit}) - uintBitsToFloat({unit})
            : uintBitsToFloat({bits} + 0x{shift << 23:08X}u)"""


def _polynomial(variable, coefficients):
    """The polynomial of ``variable`` in Horner's form, the constant term first in ``coefficients``."""
    text = repr(coefficients[-1])
    for coefficient in reversed(coefficients[:-1]):
        sign = "-" if coefficient < 0 else "+"
        text = f"({text} * {variable} {sign} {abs(coefficient)!r})"
    return text


_EXPM1 = [0.5, 0.1666653752, 0.0416662656, 0.0083672395, 0.0013947582]
_LOG1P = [0.6666666269, 0.4000035524, 0.2853586674, 0.23610983789]
_SINE = [
    -5.1677126884,
    2.550163269,
    -0.5992513299,
    0.082046479,
    -0.0070221634,
]
_ERF = [
    0.1283791661,
    -0.3761263192,
    0.1128368974,
    -0.0268590935,
    0.0052002766,
    -0.000813416,
    8.3340987e-05,
]
_ERFCX = [
    1.253008008,
    -0.1356210411,
    -0.0475623086,
    0.1296426058,
    -0.1192738041,
    0.0683380664,
    -0.0237628799,
    0.0023910881,
    0.0018345426,
    -0.0005292217,
]
_GAMMA = [
    0.8862269521,
    0.0323381908,
    0.4148077071,
    -0.1072807908,
    0.1448282748,
    -0.0777932629,
    0.056602668,
    -0.0358664878,
    0.0345341191,
    -0.0244480353,
]
_LOG_GAMMA_1 = [
    -0.5772156715,
    0.8224670291,
    -0.4006851614,
    0.2705812454,
    -0.2074146569,
    0.169557333,
    -0.1433691084,
    0.1252380759,
    -0.1187874079,
    0.1046775207,
    -0.0503974333,
    0.0529156141,
    -0.1778964251,
    0.1569669098,
]
_LOG_GAMMA_2 = [
    0.4227843285,
    0.3224670291,
    -0.0673522204,
    0.0205816012,
    -0.0073874271,
    0.0028790566,
    -0.0011778432,
    0.0005698217,
    -0.000269849,
]

_ARC_TANGENT = [-0.106103234, 0.0636571124, -0.0453385189, 0.0337207094, -0.0193463936]
_ARC_SINE = [
    0.0530516282,
    0.0238748472,
    0.0141701866,
    0.0101247113,
    0.0045959507,
    0.0119418576,
]

# The functions the definitions share: name -> CrossGL source. ``{p}`` is the prefix of the helpers.
_BESSEL = {
    "j0": [
        0.015625,
        -0.0004340274027,
        6.781336651e-06,
        -6.766792637e-08,
        4.406567611e-10,
    ],
    "j1": [
        -0.0625,
        0.002604163717,
        -5.425018026e-05,
        6.765053513e-07,
        -5.267847047e-09,
    ],
    "y0": [
        -0.07380429655,
        0.1776059866,
        -0.01607389189,
        0.0005385217373,
        -9.45570082e-06,
        9.472469031e-08,
    ],
    "y1": [
        -0.1960570961,
        0.05434868485,
        -0.002955299802,
        7.163669943e-05,
        -9.897676136e-07,
        8.27793567e-09,
    ],
}
# Modulus times ``sqrt(x)`` and phase over ``1 / x`` of the Bessel functions of order 0 and 1 from 2 on, as
# polynomials of ``1 / (x * x)``, and the phase at infinity.
_BESSEL_WAVES = (
    (
        [
            0.7978844643,
            -0.04982286692,
            0.07866109908,
            -0.2845540941,
            1.03109169,
            -2.411645889,
            2.474870205,
        ],
        [
            -0.1249979362,
            0.06469433755,
            -0.1841762811,
            0.8049365878,
            -2.968299627,
            6.707051754,
            -6.578240871,
        ],
        -0.7853981634,
    ),
    (
        [
            0.7978847027,
            0.1495426446,
            -0.1490209252,
            0.4470914304,
            -1.515759587,
            3.45217514,
            -3.497252464,
        ],
        [
            0.3749971688,
            -0.1635028422,
            0.3366927505,
            -1.270537496,
            4.432868958,
            -9.779348373,
            9.473611832,
        ],
        -2.3561944902,
    ),
)


def _bessel_wave(order):
    """The Bessel function of the first or second kind for ``x >= 2``, from its modulus and phase."""
    modulus, phase, turn = _BESSEL_WAVES[order]
    return f"""float {{p}}bessel_wave{order}(float x, bool second) {{
    float r = 1.0 / x;
    float w = r * r;
    float turn = r * {_polynomial("w", phase)} - {-turn!r};
    float a = __cgl_libm_sin(x);
    float b = __cgl_libm_cos(x);
    float s = __cgl_libm_sin(turn);
    float c = __cgl_libm_cos(turn);
    float wave = second ? a * c + b * s : b * c - a * s;
    return sqrt(r) * {_polynomial("w", modulus)} * wave;
}}"""


CORE_FUNCTIONS = {
    "bessel_wave0": _bessel_wave(0),
    "bessel_wave1": _bessel_wave(1),
    # exp(x), scaled in two steps, so that a subnormal result rounds once.
    "exponential": (
        f"""float {{p}}exponential(float x) {{
    float k = floor(x * 1.4426950409 + 0.5);
    float r = (x - k * 0.693145751953125) - k * 1.4286068203e-06;
    float value = 1.0 + (r + r * r * {_polynomial("r", _EXPM1)});
    int n = clamp(int(k), -250, 250);
    int half_n = n / 2;
    return value * uintBitsToFloat(uint(half_n + 127) << 23u) * uintBitsToFloat(uint(n - half_n + 127) << 23u);
}}"""
    ),
    # sin(pi * r) for |r| <= 1/2.
    "sine": (
        f"""float {{p}}sine(float r) {{
    float q = r * r;
    return r * 3.1415927410125732 + r * (q * {_polynomial('q', _SINE)} - 8.7422780126e-08);
}}"""
    ),
    # atan(a) / pi for 0 <= a <= 1.
    "arc_tangent": (
        f"""float {{p}}arc_tangent(float a) {{
    float t = a > 0.4142135 ? (a - 1.0) / (a + 1.0) : a;
    float q = t * t;
    float value = t * 0.31830987334251404 + t * (q * {_polynomial("q", _ARC_TANGENT)} + 1.2841276e-08);
    return a > 0.4142135 ? 0.25 + value : value;
}}"""
    ),
    # asin(a) / pi for 0 <= a <= 1/2.
    "arc_sine": (
        f"""float {{p}}arc_sine(float a) {{
    float q = a * a;
    return a * 0.31830987334251404 + a * (q * {_polynomial("q", _ARC_SINE)} + 1.2841276e-08);
}}"""
    ),
    # erfc(a) for a >= 1/2.
    "erfc_tail": (
        f"""float {{p}}erfc_tail(float x) {{
    float a = min(x, 11.0);
    float q = (a - 3.0) / (a + 3.0);
    float scaled = {_polynomial('q', _ERFCX)} / (1.0 + 2.0 * a);
    float high = uintBitsToFloat(floatBitsToUint(a) & 0xFFFFF000u);
    float rest = (high - a) * (a + high);
    float small = 1.0 + rest * (1.0 + rest * (0.5 + rest * (0.1666666667 + rest * 0.0416666667)));
    return scaled * small * {{p}}exponential(-high * high);
}}"""
    ),
    # log(gamma(a)) for a > 0.
    "log_gamma": (
        f"""float {{p}}log_gamma(float a) {{
    if (a < 1.5) {{
        float f = a < 0.5 ? a : a - 1.0;
        float near_one = f * {_polynomial('f', _LOG_GAMMA_1)};
        return a < 0.5 ? near_one - log(a) : near_one;
    }}
    if (a >= 8.0) {{
        float t = 1.0 / a;
        float series = t * (0.0833333283 + t * t * (-0.0027772363 + t * t * 0.0007619188));
        return (a - 0.5) * (log(a) - 1.0) + (0.4189385332 + series);
    }}
    float y = a;
    float product = 1.0;
    for (int i = 0; i < 6; i++) {{
        if (y >= 2.5) {{
            y = y - 1.0;
            product = product * y;
        }}
    }}
    float f = y - 2.0;
    float near_two = f * {_polynomial('f', _LOG_GAMMA_2)};
    return product > 1.0 ? near_two + log(product) : near_two;
}}"""
    ),
}

_F = "f32"
_INFINITY = "uintBitsToFloat(0x7F800000u)"
_NAN = "uintBitsToFloat(0x7FC00000u)"
_SIGN = "(floatBitsToUint(x) & 0x80000000u)"


def _remainder(start="", ending=""):
    """The body of ``remainder``. ``count`` holds the low bits of the quotient's size when ``ending`` runs."""
    return f"""{start}
    uint m = floatBitsToUint(x) & 0x7FFFFFFFu;
    uint d = floatBitsToUint(y) & 0x7FFFFFFFu;
    if (m >= 0x7F800000u || d == 0u || d > 0x7F800000u) {{
        return {_NAN};
    }}
    if (m == 0u || d == 0x7F800000u) {{
        return x;
    }}
    int e = max(int(m >> 23u), 1);
    int f = max(int(d >> 23u), 1);
    m = (m & 0x007FFFFFu) | (m >= 0x00800000u ? 0x00800000u : 0u);
    d = (d & 0x007FFFFFu) | (d >= 0x00800000u ? 0x00800000u : 0u);
    for (int i = 0; i < 23; i++) {{
        if (m < 0x00800000u) {{
            m = m << 1u;
            e = e - 1;
        }}
        if (d < 0x00800000u) {{
            d = d << 1u;
            f = f - 1;
        }}
    }}
    if (e < f - 1) {{
        return x;
    }}
    bool negative = false;
    uint count = 0u;
    if (e < f) {{
        if (m > d) {{
            m = 2u * d - m;
            negative = true;
            count = 1u;
        }}
    }} else {{
        for (int i = 0; i < 280; i++) {{
            count = 2u * count + (m >= d ? 1u : 0u);
            m = m >= d ? m - d : m;
            if (e <= f) {{
                break;
            }}
            m = m << 1u;
            e = e - 1;
        }}
        if (2u * m > d || (2u * m == d && (count & 1u) == 1u)) {{
            m = d - m;
            negative = true;
            count = count + 1u;
        }}
    }}
    float value = float(m);
    if (e > 127) {{
        value = value * uintBitsToFloat(uint(e - 23) << 23u);
    }} else {{
        value = value * 7.8886090522e-31 * uintBitsToFloat(uint(e + 77) << 23u);
    }}
{ending}    uint sign = negative ? 0x80000000u : 0u;
    return uintBitsToFloat(floatBitsToUint(value) ^ sign ^ {_SIGN});"""


# Function -> (the kinds of ``T``, the result type, the parameters, the body), as in :mod:`.builtin_definitions`.
SPECIAL_FUNCTIONS = {
    "j0": (
        _F,
        "T",
        "T x",
        f"""
    float a = uintBitsToFloat(floatBitsToUint(x) & 0x7FFFFFFFu);
    if (floatBitsToUint(a) >= 0x7F800000u) {{
        return floatBitsToUint(a) == 0x7F800000u ? 0.0 : {_NAN};
    }}
    float q = a * a;
    return a < 2.0 ? 1.0 - q * (0.25 - q * {_polynomial("q", _BESSEL["j0"])}) : {{p}}bessel_wave0(a, false);""",
    ),
    "j1": (
        _F,
        "T",
        "T x",
        f"""
    float a = uintBitsToFloat(floatBitsToUint(x) & 0x7FFFFFFFu);
    if (floatBitsToUint(a) >= 0x7F800000u) {{
        return floatBitsToUint(a) == 0x7F800000u ? 0.0 : {_NAN};
    }}
    float q = a * a;
    float value = a < 2.0 ? a * (0.5 + q * {_polynomial("q", _BESSEL["j1"])}) : {{p}}bessel_wave1(a, false);
    return uintBitsToFloat(floatBitsToUint(value) ^ {_SIGN});""",
    ),
    "y0": (
        _F,
        "T",
        "T x",
        f"""
    uint size = floatBitsToUint(x);
    if (size == 0u || size == 0x80000000u) {{
        return -{_INFINITY};
    }}
    if (size >= 0x7F800000u) {{
        return size == 0x7F800000u ? 0.0 : {_NAN};
    }}
    if (x >= 2.0) {{
        return {{p}}bessel_wave0(x, true);
    }}
    float q = x * x;
    float first = 1.0 - q * (0.25 - q * {_polynomial("q", _BESSEL["j0"])});
    return 0.6366197724 * log(x) * first + {_polynomial("q", _BESSEL["y0"])};""",
    ),
    "y1": (
        _F,
        "T",
        "T x",
        f"""
    uint size = floatBitsToUint(x);
    if (size == 0u || size == 0x80000000u) {{
        return -{_INFINITY};
    }}
    if (size >= 0x7F800000u) {{
        return size == 0x7F800000u ? 0.0 : {_NAN};
    }}
    if (x >= 2.0) {{
        return {{p}}bessel_wave1(x, true);
    }}
    float q = x * x;
    float first = x * (0.5 + q * {_polynomial("q", _BESSEL["j1"])});
    return 0.6366197724 * (log(x) * first - 1.0 / x) + x * {_polynomial("q", _BESSEL["y1"])};""",
    ),
    "logb": (
        _F,
        "T",
        "T x",
        f"""
    uint size = floatBitsToUint(x) & 0x7FFFFFFFu;
    if (size >= 0x7F800000u) {{
        return size == 0x7F800000u ? {_INFINITY} : {_NAN};
    }}
    if (size == 0u) {{
        return -{_INFINITY};
    }}
    return size < 0x00800000u ? float(int(floatBitsToUint(float(size)) >> 23u) - 276) : float(int(size >> 23u) - 127);""",
    ),
    "cbrt": (
        _F,
        "T",
        "T x",
        f"""
    uint bits = floatBitsToUint(x) & 0x7FFFFFFFu;
    if (bits == 0u || bits >= 0x7F800000u) {{
        return x;
    }}
    float a = uintBitsToFloat(bits);
    float scale = 1.0;
    if (bits < 0x0C800000u) {{
        a = {_scale_small_magnitude("bits", 48)};
        scale = 0.0000152587890625;
    }} else if (bits >= 0x7E000000u) {{
        a = a * 0.125;
        scale = 2.0;
    }}
    float root = uintBitsToFloat(floatBitsToUint(a) / 3u + 709958130u);
    for (int i = 0; i < 2; i++) {{
        float cube = root * root * root;
        root = root - root * ((cube - a) / (2.0 * cube + a));
    }}
    return uintBitsToFloat(floatBitsToUint(root * scale) | {_SIGN});""",
    ),
    "hypot": (
        _F,
        "T",
        "T x, T y",
        f"""
    uint a = floatBitsToUint(x) & 0x7FFFFFFFu;
    uint b = floatBitsToUint(y) & 0x7FFFFFFFu;
    if (a == 0x7F800000u || b == 0x7F800000u) {{
        return {_INFINITY};
    }}
    uint largest = max(a, b);
    if (largest < 0x27800000u) {{
        float u = {_scale_small_magnitude("a", 96)};
        float v = {_scale_small_magnitude("b", 96)};
        float scaled = sqrt(u * u + v * v);
        if (scaled < uintBitsToFloat(0x30800000u)) {{
            return uintBitsToFloat(floatBitsToUint(scaled + uintBitsToFloat(0x30800000u)) - 0x30800000u);
        }}
        return uintBitsToFloat(floatBitsToUint(scaled) - 0x30000000u);
    }}
    if (largest < 0x5E800000u) {{
        return sqrt(x * x + y * y);
    }}
    float p = x * 8.4703294725e-22;
    float q = y * 8.4703294725e-22;
    return sqrt(p * p + q * q) * 1180591620717411303424.0;""",
    ),
    "expm1": (
        _F,
        "T",
        "T x",
        f"""
    if (x == 0.0 || (floatBitsToUint(x) & 0x7FFFFFFFu) > 0x7F800000u) {{
        return x;
    }}
    float a = clamp(x, -104.0, 104.0);
    float k = floor(a * 1.4426950409 + 0.5);
    float r = (a - k * 0.693145751953125) - k * 1.4286068203e-06;
    float value = r + r * r * {_polynomial('r', _EXPM1)};
    int n = clamp(int(k), -125, 200);
    if (n == 0) {{
        return value;
    }}
    if (n > 60) {{
        float half_scale = uintBitsToFloat(uint(n / 2 + 127) << 23u);
        return (1.0 + value) * uintBitsToFloat(uint(n - 1 - n / 2 + 127) << 23u) * half_scale * 2.0;
    }}
    float scale = uintBitsToFloat(uint(n + 127) << 23u);
    return n < 0 ? (scale - 1.0) + scale * value : scale * ((1.0 - uintBitsToFloat(uint(127 - n) << 23u)) + value);""",
    ),
    "log1p": (
        _F,
        "T",
        "T x",
        f"""
    uint size = floatBitsToUint(x) & 0x7FFFFFFFu;
    if (x < -1.0 || size > 0x7F800000u) {{
        return {_NAN};
    }}
    if (x == -1.0) {{
        return uintBitsToFloat(0xFF800000u);
    }}
    if (size == 0x7F800000u || size < 0x33000000u) {{
        return x;
    }}
    float k = 0.0;
    float f = x;
    float correction = 0.0;
    if (x < -0.2928932 || x > 0.4142135) {{
        float sum = 1.0 + x;
        uint bits = floatBitsToUint(sum) + 0x004AFB0Du;
        k = float(int(bits >> 23u) - 127);
        correction = (x > 1.0 ? 1.0 - (sum - x) : x - (sum - 1.0)) / sum;
        f = uintBitsToFloat((bits & 0x007FFFFFu) + 0x3F3504F3u) - 1.0;
    }}
    float s = f / (2.0 + f);
    float z = s * s;
    float square = 0.5 * f * f;
    float tail = s * (square + z * {_polynomial('z', _LOG1P)});
    return k * 0.693145751953125 + (f - (square - (tail + (correction + k * 1.4286068203e-06))));""",
    ),
    "erf": (
        _F,
        "T",
        "T x",
        f"""
    if ((floatBitsToUint(x) & 0x7FFFFFFFu) > 0x7F800000u) {{
        return x;
    }}
    float a = abs(x);
    if (a < 0.9) {{
        float q = x * x;
        return x + x * {_polynomial('q', _ERF)};
    }}
    float value = a > 4.0 ? 1.0 : 1.0 - {{p}}erfc_tail(a);
    return x < 0.0 ? -value : value;""",
    ),
    "erfc": (
        _F,
        "T",
        "T x",
        f"""
    if ((floatBitsToUint(x) & 0x7FFFFFFFu) > 0x7F800000u) {{
        return x;
    }}
    float a = abs(x);
    if (a < 0.5) {{
        float q = x * x;
        return 1.0 - (x + x * {_polynomial('q', _ERF)});
    }}
    float value = {{p}}erfc_tail(a);
    return x < 0.0 ? 2.0 - value : value;""",
    ),
    "tgamma": (
        _F,
        "T",
        "T x",
        f"""
    if ((floatBitsToUint(x) & 0x7FFFFFFFu) > 0x7F800000u) {{
        return x;
    }}
    if (x == 0.0) {{
        return uintBitsToFloat({_SIGN} | 0x7F800000u);
    }}
    if (x > 35.05) {{
        return {_INFINITY};
    }}
    if (x < 0.0 && (x < -8388608.0 || x == floor(x))) {{
        return {_NAN};
    }}
    if (x < -46.0) {{
        return uintBitsToFloat((uint(int(max(floor(x), -1.0e6))) & 1u) << 31u);
    }}
    float y = x;
    float over = 1.0;
    float under = 1.0;
    for (int i = 0; i < 48; i++) {{
        if (y >= 2.0) {{
            y = y - 1.0;
            over = over * y;
        }} else if (y < 1.0) {{
            under = under * y;
            y = y + 1.0;
            if (abs(under) > 1.0e25) {{
                over = over / under;
                under = 1.0;
            }}
        }}
    }}
    float t = y - 1.5;
    return {_polynomial('t', _GAMMA)} * over / under;""",
    ),
    "lgamma": (
        _F,
        "T",
        "T x",
        f"""
    if ((floatBitsToUint(x) & 0x7FFFFFFFu) > 0x7F800000u) {{
        return x;
    }}
    float a = abs(x);
    if (a > 4.1e36 || a == 0.0 || (x < 0.0 && a == floor(a))) {{
        return {_INFINITY};
    }}
    if (a < 1.0e-10) {{
        return 44.3614195558 - log(a * 18446744073709551616.0);
    }}
    float value = {{p}}log_gamma(a);
    if (x > 0.0) {{
        return value;
    }}
    float wave = abs({{p}}sine(a - floor(a + 0.5)));
    return log(3.1415927410125732 / (a * wave)) - value;""",
    ),
    "remainder": (_F, "T", "T x, T y", _remainder()),
    "remquo": (
        _F,
        "T",
        "T x, T y, out I quotient",
        _remainder(
            "\n    quotient = 0;",
            "    quotient = int(count & 0x7Fu);\n"
            "    if (((floatBitsToUint(x) ^ floatBitsToUint(y)) >> 31u) == 1u) {\n"
            "        quotient = -quotient;\n"
            "    }\n",
        ),
    ),
    "sinpi": (
        _F,
        "T",
        "T x",
        f"""
    uint size = floatBitsToUint(x) & 0x7FFFFFFFu;
    if (size >= 0x7F800000u) {{
        return {_NAN};
    }}
    float a = uintBitsToFloat(size);
    float r = a >= 8388608.0 ? 0.0 : a - floor(a + 0.5);
    uint odd = a >= 8388608.0 ? 0u : uint(floor(a + 0.5)) & 1u;
    if (r == 0.0) {{
        return uintBitsToFloat({_SIGN});
    }}
    float value = {{p}}sine(r);
    return uintBitsToFloat(floatBitsToUint(value) ^ (odd << 31u) ^ {_SIGN});""",
    ),
    "cospi": (
        _F,
        "T",
        "T x",
        f"""
    uint size = floatBitsToUint(x) & 0x7FFFFFFFu;
    if (size >= 0x7F800000u) {{
        return {_NAN};
    }}
    float a = uintBitsToFloat(size);
    uint odd = a >= 16777216.0 ? 0u : uint(a >= 8388608.0 ? a : floor(a + 0.5)) & 1u;
    float r = a >= 8388608.0 ? 0.0 : abs(a - floor(a + 0.5));
    if (r == 0.5) {{
        return 0.0;
    }}
    float value = r < 0.0625 ? 1.0 - 2.0 * {{p}}sine(0.5 * r) * {{p}}sine(0.5 * r) : {{p}}sine(0.5 - r);
    return odd == 1u ? -value : value;""",
    ),
    "asinpi": (
        _F,
        "T",
        "T x",
        f"""
    float a = abs(x);
    if (!(a <= 1.0)) {{
        return {_NAN};
    }}
    float value = a <= 0.5 ? {{p}}arc_sine(a) : 0.5 - 2.0 * {{p}}arc_sine(sqrt((1.0 - a) * 0.5));
    return uintBitsToFloat(floatBitsToUint(value) | {_SIGN});""",
    ),
    "acospi": (
        _F,
        "T",
        "T x",
        f"""
    float a = abs(x);
    if (!(a <= 1.0)) {{
        return {_NAN};
    }}
    if (a <= 0.5) {{
        float middle = {{p}}arc_sine(a);
        return x < 0.0 ? 0.5 + middle : 0.5 - middle;
    }}
    float value = 2.0 * {{p}}arc_sine(sqrt((1.0 - a) * 0.5));
    return x < 0.0 ? 1.0 - value : value;""",
    ),
    "atanpi": (
        _F,
        "T",
        "T x",
        f"""
    uint size = floatBitsToUint(x) & 0x7FFFFFFFu;
    if (size > 0x7F800000u) {{
        return x;
    }}
    float a = uintBitsToFloat(size);
    float value = a > 1.0 ? 0.5 - {{p}}arc_tangent(1.0 / a) : {{p}}arc_tangent(a);
    return uintBitsToFloat(floatBitsToUint(value) | {_SIGN});""",
    ),
    "atan2pi": (
        _F,
        "T",
        "T y, T x",
        f"""
    uint a = floatBitsToUint(y) & 0x7FFFFFFFu;
    uint b = floatBitsToUint(x) & 0x7FFFFFFFu;
    if (a > 0x7F800000u || b > 0x7F800000u) {{
        return {_NAN};
    }}
    float largest = uintBitsToFloat(max(a, b));
    float value = 0.0;
    if (a == b) {{
        value = a == 0u ? 0.0 : 0.25;
    }} else if (max(a, b) != 0x7F800000u) {{
        float scale = largest > 1.0e30 ? 9.5367431640625e-07 : 1.0;
        value = {{p}}arc_tangent((uintBitsToFloat(min(a, b)) * scale) / (largest * scale));
    }}
    value = a > b ? 0.5 - value : value;
    value = (floatBitsToUint(x) >> 31u) != 0u ? 1.0 - value : value;
    return uintBitsToFloat(floatBitsToUint(value) | (floatBitsToUint(y) & 0x80000000u));""",
    ),
    "tanpi": (
        _F,
        "T",
        "T x",
        f"""
    uint size = floatBitsToUint(x) & 0x7FFFFFFFu;
    if (size >= 0x7F800000u) {{
        return {_NAN};
    }}
    float a = uintBitsToFloat(size);
    float r = a >= 8388608.0 ? 0.0 : a - floor(a + 0.5);
    uint odd = a >= 16777216.0 ? 0u : uint(a) & 1u;
    if (r == 0.0) {{
        return uintBitsToFloat((odd << 31u) ^ {_SIGN});
    }}
    if (abs(r) == 0.5) {{
        return uintBitsToFloat(((odd << 31u) | 0x7F800000u) ^ {_SIGN});
    }}
    float value = {{p}}sine(r) / {{p}}sine(0.5 - abs(r));
    return uintBitsToFloat(floatBitsToUint(value) ^ {_SIGN});""",
    ),
}
# ``sincospi`` calls both functions as shared ones. The names with an ``f`` are the binary32 ones of CUDA and HIP.
for _name in ("sinpi", "cospi"):
    CORE_FUNCTIONS[f"{_name}_value"] = (
        f"float {{p}}{_name}_value(float x) {{\n{SPECIAL_FUNCTIONS[_name][3]}\n}}"
    )
SPECIAL_FUNCTIONS["sincospi"] = (
    _F,
    "void",
    "T x, out T s, out T c",
    "\n    s = {p}sinpi_value(x);\n    c = {p}cospi_value(x);",
)
for _name in ("remquo", "sincospi"):
    SPECIAL_FUNCTIONS[f"{_name}f"] = SPECIAL_FUNCTIONS[_name]
