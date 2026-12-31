"""Doubles computed in integers give the bits that IEEE 754 gives, on targets that have no double type.

Python's ``float`` is binary64 with rounding to nearest even, so it is the reference for the operations. The programs
run on Vulkan: WGSL and GLSL ES output as it is, Metal output after it was read again.
"""

from __future__ import annotations

import math
import random
import struct
from fractions import Fraction

import pytest

from tools.coverage import validators

from .double_values import values

TARGETS = pytest.mark.parametrize("target", ["metal", "wgsl", "gles"])
NAN, INF = math.nan, math.inf
SPECIAL = [
    0.0,
    -0.0,
    1.0,
    -1.5,
    INF,
    -INF,
    NAN,
    5e-324,
    -2.2250738585072009e-308,
    2.2250738585072014e-308,
    1.7976931348623157e308,
    2.0**-537,
    4503599627370497.5,
    -9007199254740993.0,
]


def _bits(value):
    return "nan" if math.isnan(value) else struct.pack("<d", value).hex()


def _numbers(seed, count, low=-1074, high=1023):
    generator = random.Random(seed)
    return [
        generator.choice((-1, 1))
        * math.ldexp(1 + generator.random(), generator.randint(low, high))
        for _ in range(count)
    ]


def _pairs():
    """Special values with each other, numbers of any size, and numbers whose sums cancel."""
    pairs = [(a, b) for a in SPECIAL[:8] for b in SPECIAL[:8]]
    pairs += list(zip(SPECIAL, reversed(SPECIAL)))
    pairs += list(zip(_numbers(1, 40), _numbers(2, 40)))
    pairs += list(zip(_numbers(3, 40, -3, 3), _numbers(4, 40, -3, 3)))
    pairs += list(zip(_numbers(5, 20, -545, -530), _numbers(6, 20, -545, -530)))
    return pairs


def _run(tmp_path, source, target, buffers, groups):
    if not validators.available("wgsl" if target == "wgsl" else "glsl"):
        pytest.skip("no compiler for the output")
    return values(tmp_path, source, target, buffers, groups, ".cu")


def _divide(a, b):
    if b:
        return a / b
    if a == 0 or math.isnan(a):
        return NAN
    return math.copysign(INF, math.copysign(1, a) * math.copysign(1, b))


def _remainder(a, b):
    if math.isinf(a) or b == 0 or math.isnan(a) or math.isnan(b):
        return NAN
    return math.fmod(a, b)


def _product_and_sum(a, b, c):
    """``a * b + c`` with one rounding."""
    if not all(map(math.isfinite, (a, b, c))):
        return a * b + c
    exact = Fraction(a) * Fraction(b) + Fraction(c)
    if exact == 0:
        return a * b + c if a * b == 0 else 0.0
    try:
        return float(exact)
    except OverflowError:
        return INF if exact > 0 else -INF


def _root(a):
    return math.sqrt(a) if a >= 0 else NAN


ARITHMETIC = """
extern "C" __global__ void k(const double* a, const double* b, double* o) {
    unsigned i = blockIdx.x;
    double x = a[i], y = b[i];
    o[8 * i] = x + y;
    o[8 * i + 1] = x - y;
    o[8 * i + 2] = x * y;
    o[8 * i + 3] = x / y;
    o[8 * i + 4] = sqrt(x);
    o[8 * i + 5] = fma(x, y, -1.5);
    o[8 * i + 6] = fmod(x, y);
    o[8 * i + 7] = -x;
}
"""


@TARGETS
def test_arithmetic_rounds_to_nearest_even(tmp_path, target):
    pairs = _pairs()
    expected = []
    for a, b in pairs:
        expected += [
            a + b,
            a - b,
            a * b,
            _divide(a, b),
            _root(a),
            _product_and_sum(a, b, -1.5),
            _remainder(a, b),
            -a,
        ]
    left, right = map(list, zip(*pairs))
    buffers = [("d", left), ("d", right), ("d", [9.0] * len(expected))]
    found = _run(tmp_path, ARITHMETIC, target, buffers, len(pairs))[2]
    wrong = [
        (*pairs[i // 8], "+-*/rfm~"[i % 8], got, want)
        for i, (got, want) in enumerate(zip(found, expected))
        if _bits(got) != _bits(want)
    ]
    assert not wrong, wrong[:5]


COMPARISONS = """
extern "C" __global__ void k(const double* a, const double* b, unsigned* o) {
    unsigned i = blockIdx.x;
    double x = a[i], y = b[i];
    unsigned bits = 0;
    if (x < y) bits |= 1;
    if (x <= y) bits |= 2;
    if (x > y) bits |= 4;
    if (x >= y) bits |= 8;
    if (x == y) bits |= 16;
    if (x != y) bits |= 32;
    if (x) bits |= 64;
    if (!y) bits |= 128;
    o[i] = bits | (isnan(x) ? 256 : 0) | (isinf(x) ? 512 : 0);
}
"""


@TARGETS
def test_comparisons_treat_nan_and_signed_zeros_as_ieee_does(tmp_path, target):
    pairs = _pairs() + [(a, a) for a in SPECIAL]
    expected = [
        sum(
            bit << place
            for place, bit in enumerate(
                [
                    a < b,
                    a <= b,
                    a > b,
                    a >= b,
                    a == b,
                    a != b,
                    bool(a),
                    not b,
                    math.isnan(a),
                    math.isinf(a),
                ]
            )
        )
        for a, b in pairs
    ]
    left, right = map(list, zip(*pairs))
    buffers = [("d", left), ("d", right), ("I", [0] * len(pairs))]
    assert _run(tmp_path, COMPARISONS, target, buffers, len(pairs))[2] == expected


ROUNDING = """
extern "C" __global__ void k(const double* a, double* o) {
    unsigned i = blockIdx.x;
    double x = a[i];
    o[8 * i] = floor(x);
    o[8 * i + 1] = ceil(x);
    o[8 * i + 2] = trunc(x);
    o[8 * i + 3] = rint(x);
    o[8 * i + 4] = round(x);
    o[8 * i + 5] = fabs(x);
    o[8 * i + 6] = fmin(x, 1.25);
    o[8 * i + 7] = copysign(3.0, x);
}
"""


def _whole(function, value):
    if not math.isfinite(value) or abs(value) >= 2.0**52:
        return value
    return math.copysign(float(function(value)), value)


def _away(value):
    size = math.floor(abs(value))
    return math.copysign(size + (abs(value) - size >= 0.5), value)


@TARGETS
def test_rounding_to_integers(tmp_path, target):
    numbers = SPECIAL + _numbers(7, 30, -3, 54)
    numbers += [sign * (n + 0.5) for sign in (-1, 1) for n in (0, 1, 2, 2**51 - 1)]
    numbers += [0.49999999999999994, -0.49999999999999994]
    expected = []
    for x in numbers:
        expected += [_whole(f, x) for f in (math.floor, math.ceil, math.trunc, round)]
        expected += [
            _whole(_away, x),
            abs(x),
            1.25 if math.isnan(x) else min(x, 1.25),
            math.copysign(3.0, x),
        ]
    buffers = [("d", numbers), ("d", [9.0] * len(expected))]
    found = _run(tmp_path, ROUNDING, target, buffers, len(numbers))[1]
    wrong = [
        (numbers[i // 8], i % 8, got, want)
        for i, (got, want) in enumerate(zip(found, expected))
        if _bits(got) != _bits(want) and not math.isnan(numbers[i // 8])
    ]
    assert not wrong, wrong[:5]


FROM_DOUBLE = """
extern "C" __global__ void k(const double* a, float* f, int* i, unsigned* u, long long* l, unsigned long long* m) {
    unsigned n = blockIdx.x;
    f[n] = (float)a[n];
    i[n] = (int)(a[n] * 0.5);
    u[n] = (unsigned)fabs(a[n]);
    l[n] = (long long)(a[n] * 4294967296.0);
    m[n] = (unsigned long long)(fabs(a[n]) * 4294967296.0);
}
"""


def _single(value):
    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError:
        return math.copysign(INF, value)


@TARGETS
def test_a_double_becomes_a_shorter_number(tmp_path, target):
    numbers = [0.0, -0.0, 0.99999999999, -1.9999999999, 2147483646.75, -2147483647.5]
    numbers += _numbers(8, 60, -4, 30)
    # Halfway between two floats, and just above it.
    numbers += [1 + 2.0**-24, 1 + 3 * 2.0**-24, 1 + 2.0**-24 + 2.0**-52]
    expected = [
        [_single(a) for a in numbers],
        [int(a * 0.5) for a in numbers],
        [int(abs(a)) for a in numbers],
        [int(a * 2.0**32) for a in numbers],
        [int(abs(a) * 2.0**32) for a in numbers],
    ]
    count = len(numbers)
    buffers = [("d", numbers)] + [(kind, [9] * count) for kind in "fiIqQ"]
    found = _run(tmp_path, FROM_DOUBLE, target, buffers, count)
    assert found[1:] == expected


SMALL_FLOATS = """
extern "C" __global__ void k(const double* a, float* f, double* d) {
    unsigned n = blockIdx.x;
    float x = a[n];
    f[n] = x;
    d[n] = x;
}
"""


@TARGETS
def test_floats_of_any_size_convert_both_ways(tmp_path, target):
    """The least floats, half of the least one, the largest one and what is past it."""
    numbers = [2.0**-149, 3 * 2.0**-150, 2.0**-150, 1.5 * 2.0**-150, 2.0**-1074]
    numbers += [2.0**-126 - 2.0**-151, 3.4028234663852886e38, 3.4028235677973366e38]
    numbers += [1e300, INF, -INF, *_numbers(9, 30, -152, 128)]
    singles = [_single(a) for a in numbers]
    buffers = [("d", numbers), ("I", [9] * len(numbers)), ("d", [9.0] * len(numbers))]
    source = SMALL_FLOATS.replace("float* f", "unsigned* f")
    source = source.replace("f[n] = x", "f[n] = __float_as_uint(x)")
    found = _run(tmp_path, source, target, buffers, len(numbers))
    words = [struct.unpack("<I", struct.pack("<f", a))[0] for a in singles]
    assert found[1] == words
    # A driver may take a float below 2^-126 for zero.
    normal = [i for i, a in enumerate(singles) if a == 0 or abs(a) >= 2.0**-126]
    assert [found[2][i] for i in normal] == [singles[i] for i in normal]


TO_DOUBLE = """
extern "C" __global__ void k(const float* f, const int* i, const unsigned* u, const long long* l,
                             const unsigned long long* m, double* o) {
    unsigned n = blockIdx.x;
    o[5 * n] = f[n];
    o[5 * n + 1] = i[n];
    o[5 * n + 2] = u[n];
    o[5 * n + 3] = l[n];
    o[5 * n + 4] = m[n];
}
"""


@TARGETS
def test_a_shorter_number_becomes_a_double(tmp_path, target):
    floats = [0.0, -0.0, 1.1, -3e30, INF, -INF, 1.17549435e-38, 5.0]
    signed = [0, 1, -1, 2**31 - 1, -(2**31), 12345, -7, 1 << 30]
    unsigned = [0, 1, 2**32 - 1, 2**31, 5, 3000000000, 7, 1 << 24]
    longs = [0, -1, 2**63 - 1, -(2**63), 2**53 + 1, -(2**53) - 3, 2**62 + 257, 9]
    words = [0, 1, 2**64 - 1, 2**63 + 1025, 2**63 + 1024, 2**53 + 3, 2**64 - 1024, 9]
    floats = [_single(value) for value in floats]
    expected = [
        float(value)
        for group in zip(floats, signed, unsigned, longs, words)
        for value in group
    ]
    buffers = [("f", floats), ("i", signed), ("I", unsigned), ("q", longs)]
    buffers += [("Q", words), ("d", [9.0] * 40)]
    found = _run(tmp_path, TO_DOUBLE, target, buffers, 8)[5]
    assert list(map(_bits, found)) == list(map(_bits, expected))


@TARGETS
def test_arithmetic_quiets_first_nan_without_losing_sign_or_payload(tmp_path, target):
    # Use words throughout. Loading a signalling NaN as a host float can quiet it.
    source = """
    extern "C" __global__ void k(const double* a, double* o) {
        unsigned i = blockIdx.x;
        double x = a[i], y = a[1 - i];
        o[9 * i] = x + y;
        o[9 * i + 1] = 1.0 - x;
        o[9 * i + 2] = x * y;
        o[9 * i + 3] = 1.0 / x;
        o[9 * i + 4] = sqrt(x);
        o[9 * i + 5] = fmod(x, y);
        o[9 * i + 6] = fma(x, 1.0, y);
        o[9 * i + 7] = fma(1.0, x, y);
        o[9 * i + 8] = fma(1.0, 1.0, x);
    }
    """
    words = [0xFFF0000000000173, 0x7FF8FFFEFFFDFFFC]
    expected = [word | (1 << 51) for word in words for _ in range(9)]
    buffers = [("Q", words), ("Q", [0] * len(expected))]
    assert _run(tmp_path, source, target, buffers, len(words))[1] == expected


@TARGETS
@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_integral_rounding_quiets_nans_but_sign_operations_keep_their_bits(
    tmp_path, target, suffix
):
    source = """
    extern "C" __global__ void k(const double* a, double* o) {
        unsigned i = blockIdx.x;
        double x = a[i];
        o[7 * i] = floor(x);
        o[7 * i + 1] = ceil(x);
        o[7 * i + 2] = trunc(x);
        o[7 * i + 3] = rint(x);
        o[7 * i + 4] = round(x);
        o[7 * i + 5] = fabs(x);
        o[7 * i + 6] = -x;
    }
    """
    words = [0xFFF0000000000173, 0x7FF4000000000000, 0x7FF0000000000000]
    expected = []
    for word in words:
        rounded = word | (1 << 51) if word & ((1 << 52) - 1) else word
        # NVCC emits PTX abs.f64, while HIP clears even a NaN's sign.
        magnitude = word & ((1 << 63) - 1)
        absolute = (
            word if suffix == ".cu" and magnitude > 0x7FF0000000000000 else magnitude
        )
        expected.extend([rounded] * 5 + [absolute, word ^ (1 << 63)])
    buffers = [("Q", words), ("Q", [0] * len(expected))]
    assert values(tmp_path, source, target, buffers, len(words), suffix)[1] == expected


@TARGETS
def test_fmin_fmax_choose_the_zero_sign_independently_of_operand_order(
    tmp_path, target
):
    source = """
    extern "C" __global__ void k(const double* a, double* o) {
        unsigned i = blockIdx.x;
        double x = a[i], y = a[1 - i];
        o[4 * i] = fmin(x, y);
        o[4 * i + 1] = fmax(x, y);
        o[4 * i + 2] = fmin(x, x);
        o[4 * i + 3] = fmax(x, x);
    }
    """
    negative = 1 << 63
    buffers = [("Q", [0, negative]), ("Q", [1] * 8)]
    expected = [negative, 0, 0, 0, negative, 0, negative, negative]
    assert _run(tmp_path, source, target, buffers, 2)[1] == expected


@TARGETS
def test_extrema_return_the_number_or_quiet_the_second_nan(tmp_path, target):
    source = """
    extern "C" __global__ void k(const double* a, double* o) {
        unsigned i = blockIdx.x;
        double x = a[i], y = a[1 - i];
        o[5 * i] = fmin(x, y);
        o[5 * i + 1] = fmax(x, y);
        o[5 * i + 2] = fmin(x, -1.0);
        o[5 * i + 3] = fmax(-1.0, x);
        o[5 * i + 4] = x + y;
    }
    """
    words = [0x7FF8000000000042, 0xFFF0000000000017]
    first, second = (word | (1 << 51) for word in words)
    number = 0xBFF0000000000000
    expected = [second, second, number, number, first]
    expected += [first, first, number, number, second]
    buffers = [("Q", words), ("Q", [0] * len(expected))]
    assert _run(tmp_path, source, target, buffers, 2)[1] == expected
