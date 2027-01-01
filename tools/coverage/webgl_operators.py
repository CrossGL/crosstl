"""Exact WebGL operator results for the 16 integer and fractional input pairs."""

import math

from . import scalar_operators

# Keep the scalar in the first channel. The sum can hide a lane swap,
# compensating errors, or the low bit of either product component.
WITNESSES = {
    **dict.fromkeys(
        sorted(scalar_operators.FOUR_BLOCKS), "witness1, witness2, witness3"
    ),
    "vector-scalar-product": "w.x, w.y, 3.0",
    "matrix-product": "v.x, v.y, 3.0",
    "vector-matrix-product": "v.x, v.y, 3.0",
    # The first entry ranges from -5.25 to 17.25. Return 32 if the
    # fourth entry changed, leaving red for the original weighted sum.
    "matrix-arithmetic": "r[1][1] == 18.0 ? r[0][0] : 32.0, r[0][1], r[1][0]",
    # Check each copy even if the compiler folds the stored flag to true.
    # Any failed check returns a value outside the nonnegative range.
    "chained-assignment": (
        "stored && j == iin[i] + 1 && k == j ? a : -1.0, "
        "v.x == 1.0 && v.y == float(iin[i] + 1) ? b : -1.0, "
        "w.x == 1.0 && w.y == float(iin[i] + 1) ? c : -1.0"
    ),
    # The packed results can hide lost writes or a change to the flag
    # or index. An incorrect guard yields -1 outside the expected range.
    "vector-compound-assignment": "added && v.w == 3.0 ? v.x : -1.0, v.y, v.z",
    "indexed-compound-assignment": (
        "a[0] == 0.0 && k == (iin[i] & 1) + 2 ? a[1] : -1.0, a[2], a[3]"
    ),
    # Return the varying matrix entry and both column sums. Reserve -1
    # for an error in any of the three constant entries.
    "matrix-compound-assignment": (
        "m[0][1] == 12.0 ? m[0][0] : -1.0, "
        "m[1][0] == 4.0 && m[1][1] == 5.0 ? v.x : -1.0, v.y"
    ),
    # The weighted sum omits three off-diagonal values. Read those back
    # directly and reserve 32 for any error in the other five components.
    "matrix-negation": (
        "n[0][0] == -float(iin[i]) && n[1][1] == -3.0 ? n[1][0] : 32.0, "
        "p[0][0] == -3.0 * float(iin[i]) && p[1][1] == -9.0 ? p[0][1] : 32.0, "
        "n[0][1] == -1.0 ? p[1][0] : 32.0"
    ),
}


def _mask(*bits):
    return sum(int(bit) << i for i, bit in enumerate(bits))


def _weighted(base, *values):
    return sum(v * base**i for i, v in enumerate(values))


def _vectors(k, f):
    # The first components of b in the signed and unsigned arithmetic probes.
    doubled, tripled = 2 * k + 1, 3 * k + 1
    step = 1 << (k & 3)
    x, y = f < 0, k < 8
    odd = bool(k & 1)
    eq = x == (not odd)
    return {
        "vector-scalar-product": (2 * f + 2, 2 * f, 2, 3),
        "vector-comparison": _mask(x, x or y, x and y, k == 4),
        "integer-vector-arithmetic": (
            (k ^ (doubled & 6)) * 100 + 70 + doubled // 3 + doubled % 4 + 6000
        ),
        "vector-compound-assignment": (
            _weighted(64, 0.5 * k, 1.125, 2) + 3 * 65536,
            0.5 * k,
            1.125,
            2,
        ),
        "unsigned-vector-arithmetic": (
            (tripled // 2 | (k & 8))
            + 15 * 64
            + (tripled // 5 + tripled % 4) * 1024
            + 36 * 65536
        ),
        "vector-unary-operators": (
            -f + 32 - 256 * k + 3 * 4096 + (-k - 1) * 65536 + 2 * 1048576
        ),
        "vector-scalar-arithmetic": (
            11
            + f
            + 4 * (1 - step + 128 / step + 256 * (step + 3))
            + (57 + 31 * k) * 16384
        ),
        "vector-shift": (
            k * step
            + 20
            + (k // 2) * 256
            + ((k + 64) // step) * 2048
            + 262144
            + 8 * k * 32768
            + 4194304
        ),
        "vector-bitwise": (
            ((k & 5) | (k ^ 9))
            + 16 * (((-6 & 3 * k) | (-6 ^ 9)) + 16)
            + ((15 - k) + 80) * 256
            + (3 - (k & 3)) * 32768
            + 15 * 131072
            + 3 * 2097152
        ),
        "integer-vector-comparison": _mask(
            k < 4, True, k >= 4, k > 5, k <= 9, True, k != 3, False
        ),
        "bool-vector-logic": _mask(
            not x, k <= 2, eq, eq and k > 2, not eq or k <= 2, k <= 2, odd
        ),
    }


def _updates(k, f):
    doubled = 2 * k + 1
    odd = bool(k & 1)
    comma = 2 if k > 7 else 4
    # slot() increments its index before returning it. Start at zero or one.
    indexed = (0, 1, 9.5, 12, 3) if odd else (0, 8.5, 8, 3, 2)
    # In column order, (M * N) * 2 - N, followed by its two column sums.
    matrix = (2 * k + 7, 12, 4, 5, 2 * k + 19, 9)
    return {
        "increment-decrement": _weighted(10, k + 2, k + 2, k, k),
        "compound-assignment": ((((k + 2) * 5 // 2 % 7) * 2 & 13) | 16) ^ 5,
        "matrix-compound-assignment": (
            _weighted(16, *matrix),
            matrix[0],
            matrix[4],
            matrix[5],
        ),
        "indexed-compound-assignment": (_weighted(16, *indexed), *indexed[1:4]),
        "chained-assignment": (
            _weighted(32, 2 * k, doubled, doubled * 2) + (k + 1) * 65536 + 2097152,
            2 * k,
            doubled,
            doubled * 2,
        ),
        "lvalue-increment": (
            (1, 8, 256)[k % 3] + 80 + 21 * 256 + k * 16384 + 6 * 524288 + 4 * f + 160
        ),
        "increment-in-index": k + 4 * 32 + 2 * 1024 + 32768 + 3 * 65536,
        "comma-operator": 2 * (k + 3) + comma * 576 + (comma + k + 3) * 4096,
    }


def values(k, f):
    """Evaluate the operator templates independently of either compiler.

    Components use the same positional weights as the probes, so changes in
    individual lanes or in the old and new values of an update remain visible.
    """
    # All input values are exact, all shifts are in range, and no divisor is zero.
    s = k - 8
    u = s & 0xFFFFFFFF
    high, odd = k > 7, bool(k & 1)
    v = k - 7.5
    # M * (N * (1, k)), where N * (1, k) is (1 + k/2, 3*k).
    x, y = 7 * k + 0.5 * k * k, 1 + 9.5 * k
    # (M + N) * 2 - 0.5 * N, followed by adding M, in column order.
    arithmetic = (3 * f + 6, 3 + 1.5 * k, 13.5, 18)
    return {
        **_vectors(k, f),
        **_updates(k, f),
        "integer-arithmetic": 2 * k + 2,
        "float-arithmetic": f * 1.75 + 1,
        "integer-division": (k + 7) // 3 + (k + 7) % 5,
        "unsigned-division": (k + 7) // 3 + (k + 7) % 5,
        "signed-shift": 4 * k + s // 2,
        "unsigned-shift": 8 + 8 * k,
        "bitwise-logic": scalar_operators.bitwise_values(k),
        "negation": -f - k,
        "signed-comparison": _mask(s < 3, s >= -2, s == 4, s != 0),
        "unsigned-comparison": _mask(u < 4, u >= 2**31, u > 5, u <= 2),
        "float-comparison": _mask(s <= 0, s >= 2, s == 3, s != -4),
        "boolean-logic": _mask(not high, high == odd, high != odd),
        "bool-conversion": _mask(high, bool(k & 2)),
        "float-to-integer": int(f) + int(f + 4),
        "integer-to-float": 1.5 * k - 4,
        "signed-to-unsigned": k + (15 if k < 8 else 0),
        "matrix-vector-product": 1 + 3 * f,
        "matrix-product": (x + 2 * y, x, y, 3),
        "vector-matrix-product": (8 * k + 4, 2 * k, 2 + 3 * k, 3),
        "unsigned-wraparound": scalar_operators.wrap_values(k),
        "operator-precedence": (
            ((((k + 3) * 4 & 60) ^ (2 * k)) | 1)
            + 64 * (17 - k + k // 2 * 3)
            + 2 * f
            - 3
        ),
        "matrix-arithmetic": (_weighted(10, *arithmetic), *arithmetic[:3]),
        "implicit-conversion": _weighted(16, k, k * 0.5 + 1, k * 0.25 + 3),
        "unsigned-float-conversion": scalar_operators.unsigned_float_values(k),
        "signed-division": _weighted(
            16, int(s / (5 if odd else -3)), int(s / 2), s // 2, int(-5 * s / 4)
        ),
        "matrix-negation": (-k - 16 - 3 * 256 - 9 * 4096 - 3 * k * 65536, -1, -3, -3),
        "unsigned-negation": scalar_operators.negation_values(k),
        "float-remainder": _weighted(
            8,
            math.fmod(v, 2),
            math.fmod(v, 3),
            math.fmod(v, 4),
            math.fmod(-v, -2),
            math.fmod(v * 3, 4),
        ),
        "logical-xor": _mask(high != odd, (high != odd) != (k == 3), high),
        "aggregate-equality": (
            (1 if k % 4 == 2 else 2) + (4 if k == 5 else 8) + (16 if odd else 32)
        ),
        "nested-unary": (
            19 * (k * 0.5 - 3.75) + 64 * (2 * k + 1) + 4096 * k + 65536 * (k > 3)
        ),
    }
