"""Methods of ``f32`` that CrossGL has no expression for, and ``spirv_std::float``'s packing functions.

:data:`FLOAT_TEMPLATES` holds the methods in the form of :mod:`.glam_functions`, whose module docstring explains it:

- ``cbrt`` scales subnormals up by 2^24 before the power and its result down by 2^8. The Newton correction
  uses ``|x| / root² - root`` so the cube of a rounded-up root need never fit in a float. For a subnormal,
  set the exponent to -102 and subtract 2^-102. The difference is exactly the significand times 2^-125
  without a denormal arithmetic input or an integer-to-float conversion.
  Restore the sign from the original bits on devices that treat denormals as zero.
- ``exp_m1`` and ``ln_1p`` keep their relative precision near zero, where ``exp(x) - 1`` and ``log(1 + x)`` cancel:
  ``exp_m1`` sums the Taylor series for ``|x| < 0.5``, and ``ln_1p`` the series of ``2 atanh(x / (2 + x))`` for
  ``|x| < 0.3``. The first terms left out are below half a unit in the last place. At ``|x| <= 2^-25``,
  the correction to ``ln_1p(x)`` is bounded by ``x*x / (2 * (1 - |x|))``, less than half an ulp for nonzero x.
  Return x directly there so halving a tiny argument does not discard its low bit.
- ``integer_decode`` restores the implicit significand bit for normal values. For subnormals, the exponent
  field is one lower than the effective exponent, so the significand shifts left once.
- ``hypot`` scales by the larger operand, so the squares do not overflow. ``abs_sub`` is C's ``fdim``.
- ``is_normal``, ``is_subnormal`` and ``classify`` read the exponent bits. ``classify`` gives the discriminant of
  ``core::num::FpCategory``: ``Nan`` 0, ``Infinite`` 1, ``Zero`` 2, ``Subnormal`` 3 and ``Normal`` 4.

``spirv_std::float``'s packing functions are the GLSL.std.450 instructions of CrossGL's ``pack`` and ``unpack``
functions (rust-gpu 0.11, ``crates/spirv-std/src/float.rs``). ``f32_to_f16`` packs ``(x, 0)`` and ``f16_to_f32`` reads
the low half.
"""

from __future__ import annotations

__all__ = ["FLOAT_TEMPLATES", "FP_CATEGORIES", "RustCoreFunctionMixin"]

FLOAT_TEMPLATES = """
TUPLE(uint64_t, int16_t, int8_t) float_integer_decode(float x) {
  uint bits = floatBitsToUint(x);
  uint exponent = (bits >> 23u) & 255u;
  uint fraction = bits & 0x7fffffu;
  uint mantissa = exponent == 0u ? (fraction << 1u) : (fraction | 0x800000u);
  int sign = (bits >> 31u) == 0u ? 1 : -1;
  return TUPLE(uint64_t, int16_t, int8_t)(uint64_t(mantissa), int16_t(int(exponent) - 150), int8_t(sign));
}
TUPLE(uint64_t, int16_t, int8_t) double_integer_decode(double x) {
  uint64_t bits = uint64_t(doubleBitsToLong(x));
  uint exponent = uint(bits >> 52u) & 2047u;
  uint64_t leading = uint64_t(1) << 52u;
  uint64_t fraction = bits & (leading - uint64_t(1));
  uint64_t mantissa = exponent == 0u ? (fraction << 1u) : (fraction | leading);
  int sign = uint(bits >> 63u) == 0u ? 1 : -1;
  return TUPLE(uint64_t, int16_t, int8_t)(mantissa, int16_t(int(exponent) - 1075), int8_t(sign));
}
float float_cbrt(float x) {
  uint bits = floatBitsToUint(x);
  uint magnitude = bits & 0x7fffffffu;
  if (magnitude == 0u || magnitude >= 0x7f800000u) { return x; }
  float size = abs(x);
  float scale = 1.0;
  if (magnitude < 0x00800000u) {
    size = uintBitsToFloat(magnitude | 0x0c800000u) - uintBitsToFloat(0x0c800000u);
    scale = 0.00390625;
  }
  float root = pow(size, 0.33333334);
  root = (root + (size / (root * root) - root) / 3.0) * scale;
  return bits >= 0x80000000u ? -root : root;
}
float float_exp_m1(float x) {
  if (x == 0.0) { return x; }
  if (abs(x) < 0.5) {
    float tail = 0.0013888889 + x * (0.0001984127 + x * (0.0000248015873 + x * 0.00000275573192));
    tail = 0.5 + x * (0.16666667 + x * (0.041666668 + x * (0.0083333333 + x * tail)));
    return x + x * x * tail;
  }
  return exp(x) - 1.0;
}
float float_ln_1p(float x) {
  if (abs(x) <= 2.98023223876953125e-8) { return x; }
  if (abs(x) < 0.3) {
    float s = x / (2.0 + x);
    float t = s * s;
    float tail = 0.14285715 + t * (0.11111111 + t * (0.09090909 + t * 0.07692308));
    return 2.0 * s + 2.0 * s * t * (0.33333334 + t * (0.2 + t * tail));
  }
  return log(1.0 + x);
}
TUPLE(float, float) float_sin_cos(float x) { return TUPLE(float, float)(sin(x), cos(x)); }
float float_hypot(float x, float y) {
  if (isinf(x)) { return abs(x); }
  if (isinf(y)) { return abs(y); }
  if (isnan(x) || isnan(y)) { return x + y; }
  float large = max(abs(x), abs(y));
  float small = min(abs(x), abs(y));
  if (large == 0.0) { return large; }
  float ratio = small / large;
  return large * sqrt(1.0 + ratio * ratio);
}
float float_abs_sub(float x, float y) { return x <= y ? 0.0 : x - y; }
bool float_is_normal(float x) {
  uint exponent = (floatBitsToUint(x) >> 23u) & 255u;
  return exponent != 0u && exponent != 255u;
}
bool float_is_subnormal(float x) {
  uint size = floatBitsToUint(x) & 0x7FFFFFFFu;
  return size != 0u && size < 0x00800000u;
}
uint float_classify(float x) {
  uint size = floatBitsToUint(x) & 0x7FFFFFFFu;
  if (size > 0x7F800000u) { return 0u; }
  if (size == 0x7F800000u) { return 1u; }
  if (size == 0u) { return 2u; }
  return size < 0x00800000u ? 3u : 4u;
}
"""

FP_CATEGORIES = {"Nan": 0, "Infinite": 1, "Zero": 2, "Subnormal": 3, "Normal": 4}

# The functions of spirv_std::float: the CrossGL expression of their operand and the type of the result.
_PACKING = {
    "vec2_to_f16x2": ("packHalf2x16({0})", "uint"),
    "f16x2_to_vec2": ("unpackHalf2x16({0})", "vec2"),
    "f32_to_f16": ("packHalf2x16(vec2({0}, 0.0))", "uint"),
    "f16_to_f32": ("unpackHalf2x16({0}).x", "float"),
    "vec4_to_u8x4_snorm": ("packSnorm4x8({0})", "uint"),
    "u8x4_to_vec4_snorm": ("unpackSnorm4x8({0})", "vec4"),
    "vec4_to_u8x4_unorm": ("packUnorm4x8({0})", "uint"),
    "u8x4_to_vec4_unorm": ("unpackUnorm4x8({0})", "vec4"),
    "vec2_to_u16x2_snorm": ("packSnorm2x16({0})", "uint"),
    "u16x2_to_vec2_snorm": ("unpackSnorm2x16({0})", "vec2"),
    "vec2_to_u16x2_unorm": ("packUnorm2x16({0})", "uint"),
    "u16x2_to_vec2_unorm": ("unpackUnorm2x16({0})", "vec2"),
}


# Methods of the scalar types whose result has the type of the receiver, by the number of their operands.
_SAME_TYPE_METHODS = {
    0: frozenset(
        """abs floor ceil round trunc round_ties_even fract sqrt cbrt exp exp2 exp_m1 ln ln_1p log2 log10 sin cos tan
        asin acos atan sinh cosh tanh asinh acosh atanh to_degrees to_radians signum recip reverse_bits swap_bytes
        wrapping_neg wrapping_abs isqrt next_power_of_two""".split()
    ),
    1: frozenset(
        """min max powf powi pow atan2 rem_euclid div_euclid copysign hypot abs_sub step wrapping_add wrapping_sub
        wrapping_mul wrapping_div wrapping_rem wrapping_shl wrapping_shr saturating_add saturating_sub saturating_mul
        rotate_left rotate_right div_ceil next_multiple_of""".split()
    ),
    2: frozenset({"clamp", "mul_add", "lerp"}),
}
_PREDICATE_METHODS = frozenset(
    """is_nan is_finite is_infinite is_normal is_subnormal is_sign_positive is_sign_negative is_positive is_negative
    is_power_of_two""".split()
)
_COUNT_METHODS = frozenset(
    """count_ones count_zeros leading_zeros leading_ones trailing_zeros trailing_ones""".split()
)
_SCALARS = frozenset(
    """half float double int uint int8_t uint8_t int16_t uint16_t int64_t uint64_t""".split()
)


class RustCoreFunctionMixin:
    """Members of ``RustToCrossGLConverter`` for the functions of this module that are called by their path."""

    def packing_function(self, function_name):
        """The entry of ``_PACKING`` for the function ``function_name`` names, or ``None``."""
        if not isinstance(function_name, str):
            return None
        path = self.resolve_imported_module_path(function_name)
        module, _separator, name = path.rpartition("::")
        entry = _PACKING.get(name)
        if entry is None or self.is_user_defined_function(path):
            return None
        return entry if module in ("", "float", "spirv_std::float") else None

    def format_packing_call(self, function_name, args):
        entry = self.packing_function(function_name)
        return entry[0].format(*args) if entry is not None and len(args) == 1 else None

    def format_float_category(self, path):
        """``FpCategory::Nan`` as the number ``classify`` gives for it, or ``None``."""
        if not isinstance(path, str) or "FpCategory::" not in path:
            return None
        type_name, _separator, name = self.resolve_imported_module_path(
            path
        ).rpartition("::")
        if type_name.rsplit("::", 1)[-1] != "FpCategory" or name not in FP_CATEGORIES:
            return None
        return f"{FP_CATEGORIES[name]}u"

    def infer_scalar_method_type(self, method_name, receiver_type, args):
        """The type of a method of ``f32``, ``i32`` and the other scalars, or ``None``."""
        if not receiver_type or not isinstance(method_name, str):
            return None
        mapped = self.map_type(receiver_type)
        if mapped not in _SCALARS:
            return None
        if method_name in _SAME_TYPE_METHODS.get(len(args), ()):
            return receiver_type
        if args:
            return None
        if method_name in _PREDICATE_METHODS:
            return "bool"
        return "uint" if method_name in _COUNT_METHODS else None
