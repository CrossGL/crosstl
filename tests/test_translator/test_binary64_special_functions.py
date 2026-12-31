"""C's gamma, Bessel, error and remainder functions of ``double``, as programs compute them on Mesa's Vulkan driver.

The expected values were computed with 40 digits and rounded to binary64.
"""

from __future__ import annotations

import math
import struct

import pytest

from tests.test_translator.test_memory_views import _results

TARGETS = ("directx", "opengl", "slang", "vulkan")
# Function -> pairs of an operand and its value; ``jn`` and ``yn`` are of order 5.
VALUES = {
    "lgamma": [
        (1e-30, 69.07755278982137),
        (0.3, 1.0957979948180756),
        (1.0000001, -5.772155829918507e-08),
        (1.7, -0.09580769740706588),
        (2.5, 0.2846828704729192),
        (6.5, 5.662562059857142),
        (40.0, 106.63176026064346),
        (1000000000000.0, 26631021115915.652),
        (-0.7, 1.4524729387568078),
        (-3.5, -1.309006684993042),
    ],
    "tgamma": [
        (1e-30, 9.999999999999999e29),
        (0.5, 1.772453850905516),
        (3.7, 4.170651783796604),
        (18.25, 728810199831991.4),
        (100.5, 9.320963104082716e156),
        (171.5, 9.4833675668248e307),
        (-2.5, -0.9453087204829419),
        (-20.5, -2.834656574391335e-19),
        (-150.3, -1.5097598047749159e-263),
    ],
    "j0": [
        (0.5, 0.9384698072408129),
        (2.25, 0.08274985128873404),
        (4.0, -0.39714980986384735),
        (7.7, 0.23455913958646438),
        (1000.0, 0.024786686152420176),
    ],
    "j1": [
        (-0.5, -0.2422684576748739),
        (2.25, 0.5483783566469601),
        (4.0, -0.06604332802354913),
        (7.7, 0.181312715324588),
        (1000.0, 0.004728311907089524),
    ],
    "y0": [
        (1e-10, -14.732516272697241),
        (0.5, -0.44451873350670656),
        (2.25, 0.5200647624572783),
        (4.0, -0.016940739325064992),
        (7.7, 0.1658016324238965),
        (1000.0, 0.0047159179776228135),
    ],
    "y1": [
        (1e-10, -6366197723.675814),
        (0.5, -1.471472392670243),
        (2.25, 0.02719205773801714),
        (4.0, 0.3979257105571),
        (7.7, -0.22431847434300814),
        (1000.0, -0.024784331292351778),
    ],
    "erfinv": [
        (1e-20, 8.86226925452758e-21),
        (-0.3, -0.2724627147267543),
        (0.5, 0.4769362762044699),
        (0.75, 0.8134198475976185),
        (0.99999999999, 4.812924058944833),
    ],
    "erfcinv": [
        (1e-250, 23.914400580302193),
        (1e-10, 4.572824967389486),
        (0.3, 0.7328690779592169),
        (0.9, 0.08885599049425767),
        (1.99, -1.8213863677184494),
    ],
    "normcdfinv": [
        (1e-100, -21.273453560965326),
        (0.2, -0.8416212335729142),
        (0.6, 0.2533471031357997),
        (0.999, 3.090232306167813),
    ],
    "erfcx": [
        (-20.3, 1.859700651326472e179),
        (-1.0, 5.008980080762283),
        (0.0, 1.0),
        (3.0, 0.17900115118138996),
        (50.0, 0.011281536265323773),
        (1e20, 5.6418958354775626e-21),
    ],
    "cyl_bessel_i0": [
        (0.0, 1.0),
        (-3.0, 4.8807925858650245),
        (7.9, 389.406283282158),
        (12.0, 18948.925349296307),
        (100.0, 1.0737517071310738e42),
        (710.0, 3.345334558619656e306),
    ],
    "cyl_bessel_i1": [
        (1e-09, 5e-10),
        (-3.0, -3.9533702174026093),
        (7.9, 363.8539440845084),
        (12.0, 18141.348781638833),
        (100.0, 1.0683693903381625e42),
        (710.0, 3.3429778585097626e306),
    ],
    "jn": [
        (-0.5, -8.053627241357474e-06),
        (3.0, 0.043028434877047585),
        (20.0, 0.15116976798239498),
    ],
    "yn": [
        (0.5, -7946.301478807473),
        (3.0, -1.9059459538286738),
        (20.0, -0.10003576788953243),
    ],
}


def _words(values):
    return list(
        struct.unpack(f"<{2 * len(values)}I", struct.pack(f"<{len(values)}d", *values))
    )


def _doubles(words):
    return struct.unpack(f"<{len(words) // 2}d", struct.pack(f"<{len(words)}I", *words))


@pytest.mark.parametrize(
    "target, functions",
    [
        ("vulkan", tuple(VALUES)),
        # The driver takes long to compile the text of these targets, which inlines every call.
        ("directx", ("tgamma",)),
        ("opengl", ("erfcinv",)),
        ("slang", ("y1",)),
    ],
)
def test_values_are_near_the_exact_ones(tmp_path, target, functions):
    body, operands, expected, names = [], [], [], []
    for name in functions:
        pairs = VALUES[name]
        first = "5, " if name in ("jn", "yn") else ""
        body.append(
            f"for (int i = {len(operands)}; i < {len(operands) + len(pairs)}; i++) r[i] = {name}({first}a[i]);"
        )
        operands += [operand for operand, _value in pairs]
        expected += [value for _operand, value in pairs]
        names += [name] * len(pairs)
    source = f"__global__ void run(const double* a, double* r) {{ {' '.join(body)} }}"
    buffers = [_words(operands), [0] * 2 * len(operands)]
    _, words = _results(tmp_path, target, source, ".cu", buffers)
    for name, operand, value, wanted in zip(names, operands, _doubles(words), expected):
        assert value == pytest.approx(wanted, rel=1.5e-14, abs=0.0), (name, operand)


@pytest.mark.parametrize("target", TARGETS)
def test_remainders_are_exact(tmp_path, target):
    pairs = [
        (5.0, 2.0, 2),
        (7.0, -2.0, -4),
        (-5.0, 2.0, -2),
        (1e300, 3.7e-300, None),
        (2.5, 1.0, 2),
        (-0.0, 2.0, 0),
        (1.0, math.inf, 0),
        (3.0, -6.0, 0),
        (1e10 / 3, 0.1, None),
    ]
    count = len(pairs)
    source = f"""__global__ void run(const double* a, double* r, int* q) {{
  for (int i = 0; i < {count}; i++) {{
    int n;
    r[2 * i] = remainder(a[2 * i], a[2 * i + 1]);
    r[2 * i + 1] = remquo(a[2 * i], a[2 * i + 1], &n);
    q[i] = n;
  }}
}}"""
    operands = [value for x, y, _quotient in pairs for value in (x, y)]
    _, words, quotients = _results(
        tmp_path,
        target,
        source,
        ".hip",
        [_words(operands), [0] * 4 * count, [0] * count],
    )
    assert words == _words(
        [math.remainder(x, y) for x, y, _quotient in pairs for _ in range(2)]
    )
    for (_x, _y, wanted), quotient in zip(pairs, quotients):
        assert wanted is None or quotient == wanted & 0xFFFFFFFF


def test_the_ends_of_the_domains(tmp_path):
    source = """__global__ void run(const double* a, double* r) {
  r[0] = lgamma(a[0]); r[1] = tgamma(a[0]); r[2] = tgamma(a[1]); r[3] = y0(a[0]); r[4] = erfinv(a[1]);
  r[5] = erfcinv(a[0]); r[6] = j1(a[2]); r[7] = cyl_bessel_i0(a[2]); r[8] = y1(a[1]); r[9] = lgamma(a[1]);
  sincospi(a[3], &r[10], &r[11]);
}"""
    buffers = [_words([0.0, -1.0, math.inf, 0.75]), [0] * 24]
    _, words = _results(tmp_path, "vulkan", source, ".cu", buffers)
    r = _doubles(words)
    inf = math.inf
    assert [r[i] for i in (0, 1, 3, 4, 5, 6, 7, 9)] == [
        inf,
        inf,
        -inf,
        -inf,
        inf,
        0.0,
        inf,
        inf,
    ]
    assert math.isnan(r[2]) and math.isnan(r[8])
    assert r[10:] == pytest.approx((math.sqrt(0.5), -math.sqrt(0.5)), rel=1e-15)


@pytest.mark.parametrize("suffix, first", [(".cu", -0.0), (".hip", 0.0)])
def test_signed_zeros_of_bessel_functions_and_underflowed_gamma(
    tmp_path, suffix, first
):
    source = """__global__ void run(const double* a, double* r) {
        for (int i = 0; i < 4; ++i) {
            r[i] = j1(a[i]);
            r[4 + i] = cyl_bessel_i1(a[i]);
            r[8 + i] = tgamma(a[4 + i]);
        }
    }"""
    limits = [-0.0, 0.0, -math.inf, math.inf]
    tails = [-186.5, -187.5, -188.5, 186.5]
    inputs = _words(limits + tails)
    guard = [0xAABBCCDD, 0x11223344]
    read, result = _results(
        tmp_path, "vulkan", source, suffix, [inputs, [0xFF] * 24 + guard]
    )
    assert read == inputs
    # The sign of gamma alternates across its negative poles even where the magnitude rounds to zero.
    expected = [first, 0.0, -0.0, 0.0] + limits + [-0.0, 0.0, -0.0, math.inf]
    assert result == _words(expected) + guard


@pytest.mark.parametrize("order", [0, 1])
def test_finite_bessel_tails_and_infinite_limits(tmp_path, order):
    # Rounded from 208-bit MPFR at the exact binary64 arguments. At these magnitudes the
    # first correction to the leading phase is too small to distinguish Y0 from J1 or Y1 from -J0.
    cases = [
        (
            math.nextafter(1e300, math.inf),
            -7.972957177908853e-151,
            -3.0648177105631385e-152,
        ),
        (1e301, -2.0343300117119372e-151, 1.4925478642656395e-151),
        (2.0**1023, -1.5665258060609013e-155, 8.268754293370965e-155),
        (1e308, -2.4706564120790077e-155, 7.586687955241802e-155),
        (
            float.fromhex("0x1.fffffffffffffp1023"),
            -4.186986849585373e-155,
            4.228745848829995e-155,
        ),
    ]
    operands = [x for x, _, _ in cases] + [math.inf, -math.inf]
    source = f"""__global__ void run(const double* a, double* r) {{
        for (int i = 0; i < {len(operands)}; ++i) {{
            r[2*i] = j{order}(a[i]);
            r[2*i+1] = y{order}(a[i]);
        }}
    }}"""
    inputs = _words(operands)
    read, result = _results(
        tmp_path, "vulkan", source, ".cu", [inputs, [0xFF] * (4 * len(operands))]
    )
    assert read == inputs
    values = _doubles(result)
    for i, (x, j0, j1) in enumerate(cases):
        expected = (j1, -j0) if order else (j0, j1)
        assert values[2 * i : 2 * i + 2] == pytest.approx(
            expected, rel=1.5e-14, abs=0.0
        ), x
    assert result[-8:-2] == _words([0.0, 0.0, -0.0 if order else 0.0])
    assert math.isnan(values[-1])


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_bessel_base_orders_and_both_directions_of_recurrence(tmp_path, suffix):
    source = """__global__ void evaluate(const double* x, double* r) {
        for (int n = 0; n < 7; ++n) {
            r[n] = jn(n, -x[n]);
            r[n + 7] = yn(n, x[n]);
        }
    }"""
    inputs = _words([0.75, 1.5, 1.25, 8.0, 13.0, 1.5, 7.0])
    guard = [0x12345678, 0xCAFEBABE]
    read, result = _results(
        tmp_path, "vulkan", source, suffix, [inputs, [0xFFFFFFFF] * 28 + guard]
    )
    assert read == inputs
    assert result[-2:] == guard
    # J_n(-x) changes sign at odd orders. Y_n uses the same two base
    # orders without the reflection and always recurs upwards.
    assert _doubles(result[:-2]) == pytest.approx(
        (
            0.8642422751666486,
            -0.5579365079100996,
            0.17109113124052347,
            0.2911322070659523,
            0.21927648745906775,
            -0.001799421767360611,
            0.3391966049831796,
            -0.1371727693857724,
            -0.4123086269739113,
            -1.1931993101785539,
            0.026542159321058446,
            0.057589591236021045,
            -37.190308395498086,
            -0.19930679029227036,
        ),
        abs=0.0,
        rel=1.5e-14,
    )
