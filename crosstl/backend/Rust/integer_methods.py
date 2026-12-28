"""The methods of Rust's integer types that CrossGL has no expression for, as CrossGL functions.

The functions follow the documentation of ``core``'s ``i8`` to ``u64`` for a release build, where an operation that
overflows wraps. They are written once for every width. In a template

- ``T`` is the type itself, which starts the function's name (``uint8_t_rotate_left``), ``U`` and ``I`` are the
  unsigned and the signed type of its width;
- ``X`` is the unsigned and ``W`` the like-signed type that the function computes in: 32 bits for the 8- and 16-bit
  types, since the targets promote those anyway, and the width itself otherwise;
- ``SIZE`` is the width in bits, ``LOWEST`` and ``HIGHEST`` the limits of ``T`` as ``W``.

``OPTION(T)`` and ``TUPLE(T, bool)`` are the structures of :mod:`.glam_functions`.
"""

from __future__ import annotations

import re

__all__ = ["INTEGER_TYPES", "integer_texts"]

_EVERY = """
T T_wrapping_add(T a, T b) { return T(X(a) + X(b)); }
T T_wrapping_sub(T a, T b) { return T(X(a) - X(b)); }
T T_wrapping_mul(T a, T b) { return T(X(a) * X(b)); }
T T_wrapping_neg(T a) { return T(X(0u) - X(a)); }
T T_wrapping_shl(T a, uint n) { return T(X(a) << (n & (SIZEu - 1u))); }
T T_wrapping_shr(T a, uint n) { return T(W(a) >> (n & (SIZEu - 1u))); }
T T_unbounded_shl(T a, uint n) { return n < SIZEu ? T(X(a) << n) : T(0); }
T T_rotate_left(T a, uint n) {
  X x = X(U(a));
  uint s = n & (SIZEu - 1u);
  return s == 0u ? a : T((x << s) | (x >> (SIZEu - s)));
}
T T_rotate_right(T a, uint n) {
  X x = X(U(a));
  uint s = n & (SIZEu - 1u);
  return s == 0u ? a : T((x >> s) | (x << (SIZEu - s)));
}
uint T_count_zeros(T a) { return SIZEu - T_count_ones(a); }
uint T_leading_ones(T a) { return T_leading_zeros(T(~W(a))); }
uint T_trailing_ones(T a) { return T_trailing_zeros(T(~W(a))); }
T T_to_be(T a) { return T_swap_bytes(a); }
T T_to_le(T a) { return a; }
U T_cast_unsigned(T a) { return U(a); }
I T_cast_signed(T a) { return I(a); }
uint T_ilog2(T a) { return SIZEu - 1u - T_leading_zeros(a); }
uint T_ilog10(T a) {
  uint digits = 0u;
  for (W rest = W(a); rest >= W(10); rest /= W(10)) { digits++; }
  return digits;
}
T T_isqrt(T a) {
  X rest = X(a);
  X root = X(0u);
  X bit = X(1u) << (SIZEu - 2u);
  while (bit > rest) { bit >>= 2u; }
  while (bit != X(0u)) {
    if (rest >= root + bit) {
      rest -= root + bit;
      root = (root >> 1u) + bit;
    } else {
      root >>= 1u;
    }
    bit >>= 2u;
  }
  return T(root);
}
T T_pow(T a, uint n) {
  X result = X(1u);
  X base = X(a);
  while (n > 0u) {
    if ((n & 1u) != 0u) { result *= base; }
    n >>= 1u;
    if (n > 0u) { base *= base; }
  }
  return T(result);
}
T T_wrapping_pow(T a, uint n) { return T_pow(a, n); }
bool T_power_overflows(T a, uint n) {
  T result = T(1);
  T base = a;
  bool overflows = false;
  while (n > 0u) {
    if ((n & 1u) != 0u) {
      overflows = overflows || T_product_overflows(result, base);
      result = T_wrapping_mul(result, base);
    }
    n >>= 1u;
    if (n > 0u) {
      overflows = overflows || T_product_overflows(base, base);
      base = T_wrapping_mul(base, base);
    }
  }
  return overflows;
}
OPTION(T) T_checked_pow(T a, uint n) {
  bool overflows = T_power_overflows(a, n);
  return OPTION(T)(!overflows, overflows ? T(0) : T_pow(a, n));
}
OPTION(T) T_checked_add(T a, T b) {
  bool overflows = T_sum_overflows(a, b);
  return OPTION(T)(!overflows, overflows ? T(0) : T_wrapping_add(a, b));
}
OPTION(T) T_checked_sub(T a, T b) {
  bool overflows = T_difference_overflows(a, b);
  return OPTION(T)(!overflows, overflows ? T(0) : T_wrapping_sub(a, b));
}
OPTION(T) T_checked_mul(T a, T b) {
  bool overflows = T_product_overflows(a, b);
  return OPTION(T)(!overflows, overflows ? T(0) : T_wrapping_mul(a, b));
}
OPTION(T) T_checked_div(T a, T b) {
  if (T_quotient_is_undefined(a, b)) { return OPTION(T)(false, T(0)); }
  return OPTION(T)(true, T(W(a) / W(b)));
}
OPTION(T) T_checked_rem(T a, T b) {
  if (T_quotient_is_undefined(a, b)) { return OPTION(T)(false, T(0)); }
  return OPTION(T)(true, T(W(a) % W(b)));
}
OPTION(T) T_checked_shl(T a, uint n) { return OPTION(T)(n < SIZEu, n < SIZEu ? T(X(a) << n) : T(0)); }
OPTION(T) T_checked_shr(T a, uint n) { return OPTION(T)(n < SIZEu, n < SIZEu ? T(W(a) >> n) : T(0)); }
TUPLE(T, bool) T_overflowing_add(T a, T b) { return TUPLE(T, bool)(T_wrapping_add(a, b), T_sum_overflows(a, b)); }
TUPLE(T, bool) T_overflowing_sub(T a, T b) { return TUPLE(T, bool)(T_wrapping_sub(a, b), T_difference_overflows(a, b)); }
TUPLE(T, bool) T_overflowing_mul(T a, T b) { return TUPLE(T, bool)(T_wrapping_mul(a, b), T_product_overflows(a, b)); }
bool T_is_multiple_of(T a, T b) { return W(b) == W(0) ? W(a) == W(0) : W(a) % W(b) == W(0); }
"""

_UNSIGNED = """
bool T_sum_overflows(T a, T b) { return W(b) > HIGHEST - W(a); }
bool T_difference_overflows(T a, T b) { return W(b) > W(a); }
bool T_product_overflows(T a, T b) { return W(b) != W(0u) && W(a) > HIGHEST / W(b); }
bool T_quotient_is_undefined(T a, T b) { return W(b) == W(0u); }
T T_saturating_add(T a, T b) { return T_sum_overflows(a, b) ? T(HIGHEST) : T_wrapping_add(a, b); }
T T_saturating_sub(T a, T b) { return W(b) > W(a) ? T(0u) : T_wrapping_sub(a, b); }
T T_saturating_mul(T a, T b) { return T_product_overflows(a, b) ? T(HIGHEST) : T_wrapping_mul(a, b); }
T T_saturating_pow(T a, uint n) { return T_power_overflows(a, n) ? T(HIGHEST) : T_pow(a, n); }
T T_saturating_div(T a, T b) { return T(W(a) / W(b)); }
T T_wrapping_div(T a, T b) { return T(W(a) / W(b)); }
T T_wrapping_rem(T a, T b) { return T(W(a) % W(b)); }
T T_div_euclid(T a, T b) { return T(W(a) / W(b)); }
T T_rem_euclid(T a, T b) { return T(W(a) % W(b)); }
T T_abs_diff(T a, T b) { return W(a) > W(b) ? T(W(a) - W(b)) : T(W(b) - W(a)); }
T T_midpoint(T a, T b) { return T((W(a) & W(b)) + ((W(a) ^ W(b)) >> 1u)); }
T T_div_ceil(T a, T b) { return T(W(a) / W(b) + (W(a) % W(b) != W(0u) ? W(1u) : W(0u))); }
T T_next_multiple_of(T a, T b) {
  W rest = W(a) % W(b);
  return rest == W(0u) ? a : T(W(a) + (W(b) - rest));
}
bool T_is_power_of_two(T a) { return W(a) != W(0u) && (W(a) & (W(a) - W(1u))) == W(0u); }
T T_next_power_of_two(T a) {
  if (W(a) < W(2u)) { return T(1u); }
  uint zeros = T_leading_zeros(T(W(a) - W(1u)));
  return zeros == 0u ? T(0u) : T(W(1u) << (SIZEu - zeros));
}
OPTION(T) T_checked_next_power_of_two(T a) {
  T power = T_next_power_of_two(a);
  return OPTION(T)(W(power) != W(0u), power);
}
"""

_SIGNED = """
bool T_sum_overflows(T a, T b) {
  W sum = W(T_wrapping_add(a, b));
  return ((W(a) ^ sum) & (W(b) ^ sum)) < W(0);
}
bool T_difference_overflows(T a, T b) {
  W difference = W(T_wrapping_sub(a, b));
  return ((W(a) ^ W(b)) & (W(a) ^ difference)) < W(0);
}
bool T_product_overflows(T a, T b) {
  X x = W(a) < W(0) ? X(0u) - X(a) : X(a);
  X y = W(b) < W(0) ? X(0u) - X(b) : X(b);
  X most = X(HIGHEST) + ((W(a) < W(0)) != (W(b) < W(0)) ? X(1u) : X(0u));
  return y != X(0u) && x > most / y;
}
bool T_quotient_is_undefined(T a, T b) { return W(b) == W(0) || (W(b) == W(-1) && W(a) == LOWEST); }
T T_saturating_add(T a, T b) {
  return T_sum_overflows(a, b) ? T(W(a) < W(0) ? LOWEST : HIGHEST) : T_wrapping_add(a, b);
}
T T_saturating_sub(T a, T b) {
  return T_difference_overflows(a, b) ? T(W(a) < W(0) ? LOWEST : HIGHEST) : T_wrapping_sub(a, b);
}
T T_saturating_mul(T a, T b) {
  return T_product_overflows(a, b) ? T((W(a) < W(0)) != (W(b) < W(0)) ? LOWEST : HIGHEST) : T_wrapping_mul(a, b);
}
T T_saturating_pow(T a, uint n) {
  return T_power_overflows(a, n) ? T(W(a) < W(0) && (n & 1u) != 0u ? LOWEST : HIGHEST) : T_pow(a, n);
}
T T_saturating_div(T a, T b) { return T_quotient_is_undefined(a, b) ? T(HIGHEST) : T(W(a) / W(b)); }
T T_saturating_neg(T a) { return W(a) == LOWEST ? T(HIGHEST) : T(-W(a)); }
T T_saturating_abs(T a) { return W(a) < W(0) ? T_saturating_neg(a) : a; }
T T_wrapping_div(T a, T b) { return W(b) == W(-1) ? T_wrapping_neg(a) : T(W(a) / W(b)); }
T T_wrapping_rem(T a, T b) { return W(b) == W(-1) ? T(0) : T(W(a) % W(b)); }
T T_wrapping_abs(T a) { return W(a) < W(0) ? T_wrapping_neg(a) : a; }
T T_div_euclid(T a, T b) {
  W quotient = W(a) / W(b);
  if (W(a) - quotient * W(b) >= W(0)) { return T(quotient); }
  return T(W(b) > W(0) ? quotient - W(1) : quotient + W(1));
}
T T_rem_euclid(T a, T b) {
  W rest = W(a) - W(a) / W(b) * W(b);
  if (rest >= W(0)) { return T(rest); }
  return T(W(b) < W(0) ? rest - W(b) : rest + W(b));
}
U T_abs_diff(T a, T b) { return W(a) > W(b) ? U(X(a) - X(b)) : U(X(b) - X(a)); }
U T_unsigned_abs(T a) { return U(W(a) < W(0) ? X(0u) - X(a) : X(a)); }
T T_midpoint(T a, T b) {
  W lower = (W(a) & W(b)) + ((W(a) ^ W(b)) >> 1u);
  return T(lower < W(0) && ((W(a) ^ W(b)) & W(1)) != W(0) ? lower + W(1) : lower);
}
T T_signum(T a) { return T(W(a) > W(0) ? W(1) : (W(a) < W(0) ? W(-1) : W(0))); }
bool T_is_negative(T a) { return W(a) < W(0); }
bool T_is_positive(T a) { return W(a) > W(0); }
OPTION(T) T_checked_neg(T a) {
  bool overflows = W(a) == LOWEST;
  return OPTION(T)(!overflows, overflows ? T(0) : T(-W(a)));
}
OPTION(T) T_checked_abs(T a) {
  bool overflows = W(a) == LOWEST;
  return OPTION(T)(!overflows, overflows ? T(0) : T(abs(W(a))));
}
"""

# The bits of a value of 32 bits or less.
_WORD = """
uint T_count_ones(T a) { return uint(bitCount(uint(U(a)))); }
uint T_leading_zeros(T a) {
  uint x = uint(U(a));
  return x == 0u ? SIZEu : SIZEu - 1u - uint(findMSB(x));
}
uint T_trailing_zeros(T a) {
  uint x = uint(U(a));
  return x == 0u ? SIZEu : uint(findLSB(x));
}
T T_reverse_bits(T a) { return T(bitfieldReverse(uint(U(a))) >> (32u - SIZEu)); }
"""
_DOUBLE_WORD = """
uint T_count_ones(T a) { return uint(bitCount(uint(X(a)))) + uint(bitCount(uint(X(a) >> 32u))); }
uint T_leading_zeros(T a) {
  uint low = uint(X(a));
  uint high = uint(X(a) >> 32u);
  if (high != 0u) { return 31u - uint(findMSB(high)); }
  return low != 0u ? 63u - uint(findMSB(low)) : 64u;
}
uint T_trailing_zeros(T a) {
  uint low = uint(X(a));
  uint high = uint(X(a) >> 32u);
  if (low != 0u) { return uint(findLSB(low)); }
  return high != 0u ? 32u + uint(findLSB(high)) : 64u;
}
T T_reverse_bits(T a) {
  return T((X(bitfieldReverse(uint(X(a)))) << 32u) | X(bitfieldReverse(uint(X(a) >> 32u))));
}
T T_swap_bytes(T a) {
  return T((X(uint_swap_bytes(uint(X(a)))) << 32u) | X(uint_swap_bytes(uint(X(a) >> 32u))));
}
"""
_SWAPS = {
    8: "T T_swap_bytes(T a) { return a; }\n",
    16: (
        "T T_swap_bytes(T a) { return T(((uint(a) & 0xffu) << 8u) | ((uint(a) >> 8u) & 0xffu)); }\n"
    ),
    32: (
        """T T_swap_bytes(T a) {
  uint x = uint(a);
  return T((x << 24u) | ((x & 0xff00u) << 8u) | ((x >> 8u) & 0xff00u) | (x >> 24u));
}
"""
    ),
    64: "",
}

# The CrossGL type, its width and whether it has a sign.
INTEGER_TYPES = {
    "int8_t": (8, True),
    "uint8_t": (8, False),
    "int16_t": (16, True),
    "uint16_t": (16, False),
    "int": (32, True),
    "uint": (32, False),
    "int64_t": (64, True),
    "uint64_t": (64, False),
}
_NAME = re.compile(r"\b(?:(LOWEST|HIGHEST|T|U|I|X|W)(?=\b|_)|SIZE(?=u\b))")


def _limits(size, signed):
    if size == 64:
        highest = "(~uint64_t(0u))"
        if not signed:
            return "uint64_t(0u)", highest
        highest = f"int64_t({highest} >> 1u)"
        return f"(-{highest} - int64_t(1))", highest
    if signed:
        highest = (1 << (size - 1)) - 1
        return f"(-{highest} - 1)", str(highest)
    return "0u", f"0x{(1 << size) - 1:x}u"


def integer_texts():
    """The CrossGL text of the functions of each integer type."""
    for name, (size, signed) in INTEGER_TYPES.items():
        working = max(size, 32)
        spelled = {
            (width, sign): type_name
            for type_name, (width, sign) in INTEGER_TYPES.items()
        }
        lowest, highest = _limits(size, signed)
        names = {
            "T": name,
            "U": spelled[size, False],
            "I": spelled[size, True],
            "X": spelled[working, False],
            "W": spelled[working, signed],
            "LOWEST": lowest,
            "HIGHEST": highest,
        }
        template = (
            _EVERY
            + (_SIGNED if signed else _UNSIGNED)
            + (_DOUBLE_WORD if size == 64 else _WORD)
            + _SWAPS[size]
        )
        yield _NAME.sub(
            lambda match, names=names, size=size: (
                names[match[1]] if match[1] else str(size)
            ),
            template,
        )
