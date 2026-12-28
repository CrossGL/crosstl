"""glam's functions that CrossGL has no expression for, as CrossGL functions.

Each function repeats the operations of glam 0.34.1's portable sources (``src/f32/vec2.rs``, ``vec3.rs``, ``math.rs``,
``src/f32/scalar/quat.rs``, ``mat4.rs``, ``src/euler.rs``) in the same order, so a translation computes what glam
does. The debug-only ``glam_assert!`` checks are left out. A quaternion is the ``vec4`` of its ``x``, ``y``, ``z`` and
``w``, and a matrix keeps glam's columns.

:data:`TEMPLATES` lists the functions by the types they exist for. In a template

- ``T`` is the type itself, and starts the function's name: ``T_perp`` is ``vec2_perp`` for ``Vec2``;
- ``S`` is its scalar type, ``B``, ``U`` and ``I`` the boolean, unsigned and signed vectors of its width, ``C`` a
  matrix's column type, ``V3``, ``M3`` and so on the other vector and matrix types of its precision;
- ``EACH(x # ..)`` is ``x`` for every component ``#`` (``x``, ``y``, ..), ``COLUMNS(..)`` for every column index, and
  ``ALL(..)`` and ``ANY(..)`` join the columns' conditions. ``SUM(..)`` adds the components' terms.

A function runs in ``double`` as well where CrossGL has all its operations for ``double``, which leaves out the
trigonometric ones.
"""

from __future__ import annotations

import functools
import itertools
import re
from typing import NamedTuple

from .core_functions import FLOAT_TEMPLATES
from .integer_methods import integer_texts
from .tuple_names import tuple_struct_name, variant_struct_name

__all__ = [
    "GlamFunction",
    "called_function",
    "euler_function",
    "glam_functions",
    "to_euler_function",
]

_VECTORS = "vec2 vec3 vec4 dvec2 dvec3 dvec4"
_MATRICES = "mat2 mat3 mat4 dmat2 dmat3 dmat4"


def _checked_inverse(*, optional):
    """glam computes the determinant from the same cofactors as the inverse.

    A finite inverse can be zero after overflow in the determinant. Keep
    its success flag separate from the zero payload of a failed inverse.
    """
    signature = "OPTION(T) T_try_inverse" if optional else "T T_inverse_or_zero"
    success = "OPTION(T)(true, result)" if optional else "result"
    zero = "T(COLUMNS(C(0.0)))"
    failure = f"OPTION(T)(false, {zero})" if optional else zero
    return f"""
{signature}(T m) {{
  T adj = T_adjugate(m);
  C terms = m[0] * C(COLUMNS(adj[#][0]));
  S det = SUM(terms.#);
  if (det != 0.0) {{
    S reciprocal = 1.0 / det;
    T result = T(COLUMNS(adj[#] * reciprocal));
    if (T_is_finite(result)) {{ return {success}; }}
  }}
  return {failure};
}}
"""


TEMPLATES = (
    (
        "vec2 vec3 vec4 dvec2 dvec3 dvec4 ivec2 ivec3 ivec4 uvec2 uvec3 uvec4 bvec2 bvec3 bvec4",
        """
T T_insert_dynamic(T v, uint index, S x) { v[index] = x; return v; }
""",
    ),
    ("float", FLOAT_TEMPLATES),
    (
        _VECTORS,
        """
T T_select(B mask, T a, T b) { return T(EACH(mask.# ? a.# : b.#)); }
bool T_is_normalized(T v) { return abs(dot(v, v) - 1.0) <= 0.0002; }
bool T_abs_diff_eq(T a, T b, S limit) { return all(lessThanEqual(abs(a - b), T(limit))); }
T T_normalize_or(T v, T fallback) {
  S scale = 1.0 / length(v);
  if (S_finite(scale) && scale > 0.0) { return v * scale; }
  return fallback;
}
OPTION(T) T_try_normalize(T v) {
  S scale = 1.0 / length(v);
  if (S_finite(scale) && scale > 0.0) { return OPTION(T)(true, v * scale); }
  return OPTION(T)(false, T(0.0));
}
TUPLE(T, S) T_normalize_and_length(T v) {
  S size = length(v);
  S scale = 1.0 / size;
  if (S_finite(scale) && scale > 0.0) { return TUPLE(T, S)(v * scale, size); }
  T axis = T(0.0);
  axis.x = 1.0;
  return TUPLE(T, S)(axis, 0.0);
}
TUPLE(T, T) T_sin_cos(T v) { return TUPLE(T, T)(sin(v), cos(v)); }
T T_project_onto(T a, T b) { return b * (dot(a, b) / dot(b, b)); }
T T_reject_from(T a, T b) { return a - T_project_onto(a, b); }
T T_project_onto_normalized(T a, T b) { return b * dot(a, b); }
T T_reject_from_normalized(T a, T b) { return a - T_project_onto_normalized(a, b); }
T T_lerp_monotonic(T a, T b, S s) { return a + (b - a) * s; }
T T_move_towards(T a, T b, S distance) {
  T difference = b - a;
  S size = length(difference);
  if (size <= distance || size <= 0.0001) { return b; }
  return a + difference / size * distance;
}
T T_clamp_length(T v, S low, S high) {
  S size = dot(v, v);
  if (size < low * low) { return low * (v / sqrt(size)); }
  if (size > high * high) { return high * (v / sqrt(size)); }
  return v;
}
T T_clamp_length_max(T v, S high) {
  S size = dot(v, v);
  if (size > high * high) { return high * (v / sqrt(size)); }
  return v;
}
T T_clamp_length_min(T v, S low) {
  S size = dot(v, v);
  if (size < low * low) { return low * (v / sqrt(size)); }
  return v;
}
S T_angle_between(T a, T b) { return S_acos_approx(dot(a, b) / sqrt(dot(a, a) * dot(b, b))); }
""",
    ),
    (
        "vec2 vec3 vec4",
        """
B T_is_negative_mask(T v) {
  U bits = floatBitsToUint(v);
  return B(EACH((bits.# >> 31u) != 0u));
}
uint T_is_negative_bitmask(T v) {
  U signs = floatBitsToUint(v) >> 31u;
  return BITS(signs.#);
}
""",
    ),
    (
        "vec2 vec3 vec4 dvec2 dvec3 dvec4 ivec2 ivec3 ivec4 uvec2 uvec3 uvec4",
        """
uint T_min_position(T v) {
  uint index = 0u;
  S low = v.x;
  for (uint i = 1u; i < WIDTHu; i++) { if (v[i] < low) { low = v[i]; index = i; } }
  return index;
}
uint T_max_position(T v) {
  uint index = 0u;
  S high = v.x;
  for (uint i = 1u; i < WIDTHu; i++) { if (v[i] > high) { high = v[i]; index = i; } }
  return index;
}
T T_with_x(T v, S value) { v.x = value; return v; }
T T_with_y(T v, S value) { v.y = value; return v; }
""",
    ),
    (
        "vec3 vec4 dvec3 dvec4 ivec3 ivec4 uvec3 uvec4",
        "T T_with_z(T v, S value) { v.z = value; return v; }",
    ),
    (
        "vec4 dvec4 ivec4 uvec4",
        "T T_with_w(T v, S value) { v.w = value; return v; }",
    ),
    *(
        (
            types,
            "\n".join(
                f"T T_with_{''.join(names)}(T v, V{len(names)} value) {{ "
                + " ".join(
                    f"v.{name} = value.{'xyz'[i]};" for i, name in enumerate(names)
                )
                + " return v; }"
                for size in (2, 3)
                for names in itertools.permutations(components, size)
                if size < len(components)
            ),
        )
        for types, components in (
            ("vec3 dvec3 ivec3 uvec3", "xyz"),
            ("vec4 dvec4 ivec4 uvec4", "xyzw"),
        )
    ),
    (
        "ivec2 ivec3 ivec4 uvec2 uvec3 uvec4 bvec2 bvec3 bvec4",
        """
T T_select(B mask, T a, T b) { return T(EACH(mask.# ? a.# : b.#)); }
""",
    ),
    (
        "int",
        """
T T_saturating_add_unsigned(T a, uint b) {
  return b > 0x7fffffffu - uint(a) ? 2147483647 : T(uint(a) + b);
}
T T_saturating_sub_unsigned(T a, uint b) {
  return b > uint(a) - 0x80000000u ? -2147483647 - 1 : T(uint(a) - b);
}
T T_saturating_div(T a, T b) {
  if (b == -1) { return a == -2147483647 - 1 ? 2147483647 : -a; }
  return a / b;
}
T T_wrapping_div(T a, T b) { return b == -1 ? T(0u - uint(a)) : a / b; }
T T_pow(T base, uint n) {
  T result = T(1);
  while (n > 0u) {
    if ((n & 1u) != 0u) { result *= base; }
    n >>= 1u;
    if (n > 0u) { base *= base; }
  }
  return result;
}
OPTION(T) T_checked_add(T a, T b) {
  T sum = T(uint(a) + uint(b));
  bool overflows = ((a ^ sum) & (b ^ sum)) < 0;
  return OPTION(T)(!overflows, overflows ? 0 : sum);
}
OPTION(T) T_checked_sub(T a, T b) {
  T difference = T(uint(a) - uint(b));
  bool overflows = ((a ^ b) & (a ^ difference)) < 0;
  return OPTION(T)(!overflows, overflows ? 0 : difference);
}
OPTION(T) T_checked_mul(T a, T b) {
  bool overflows = T_product_overflows(a, b);
  return OPTION(T)(!overflows, overflows ? 0 : T(uint(a) * uint(b)));
}
OPTION(T) T_checked_div(T a, T b) {
  if (b == 0 || (b == -1 && a == -2147483647 - 1)) { return OPTION(T)(false, 0); }
  return OPTION(T)(true, a / b);
}
OPTION(T) T_checked_rem(T a, T b) {
  if (b == 0 || (b == -1 && a == -2147483647 - 1)) { return OPTION(T)(false, 0); }
  return OPTION(T)(true, a % b);
}
OPTION(T) T_checked_neg(T a) {
  bool overflows = a == -2147483647 - 1;
  return OPTION(T)(!overflows, overflows ? 0 : -a);
}
OPTION(T) T_checked_abs(T a) {
  bool overflows = a == -2147483647 - 1;
  return OPTION(T)(!overflows, overflows ? 0 : abs(a));
}
OPTION(T) T_checked_shl(T a, uint n) { return OPTION(T)(n < 32u, n < 32u ? a << n : 0); }
OPTION(T) T_checked_shr(T a, uint n) { return OPTION(T)(n < 32u, n < 32u ? a >> n : 0); }
OPTION(T) T_checked_add_unsigned(T a, uint b) {
  bool overflows = b > 0x7fffffffu - uint(a);
  return OPTION(T)(!overflows, overflows ? 0 : T(uint(a) + b));
}
OPTION(T) T_checked_sub_unsigned(T a, uint b) {
  bool overflows = b > uint(a) - 0x80000000u;
  return OPTION(T)(!overflows, overflows ? 0 : T(uint(a) - b));
}
bool T_product_overflows(T a, T b) {
  uint x = a < 0 ? 0u - uint(a) : uint(a);
  uint y = b < 0 ? 0u - uint(b) : uint(b);
  return y != 0u && x > ((a < 0) != (b < 0) ? 0x80000000u : 0x7fffffffu) / y;
}
bool T_quotient_is_undefined(T a, T b) { return b == 0 || (b == -1 && a == -2147483647 - 1); }
uint T_abs_diff(T a, T b) { return a > b ? uint(a) - uint(b) : uint(b) - uint(a); }
""",
    ),
    (
        "uint",
        """
T T_saturating_add_signed(T a, int b) {
  if (b >= 0) { return T(b) > 0xffffffffu - a ? 0xffffffffu : a + T(b); }
  return 0u - T(b) > a ? 0u : a + T(b);
}
T T_abs_diff(T a, T b) { return a > b ? a - b : b - a; }
OPTION(T) T_checked_add_signed(T a, int b) {
  bool overflows = b < 0 ? 0u - T(b) > a : T(b) > 0xffffffffu - a;
  return OPTION(T)(!overflows, overflows ? 0u : a + T(b));
}
bool T_product_overflows(T a, T b) { return b != 0u && a > 0xffffffffu / b; }
bool T_quotient_is_undefined(T a, T b) { return b == 0u; }
T T_pow(T base, uint n) {
  T result = T(1);
  while (n > 0u) {
    if ((n & 1u) != 0u) { result *= base; }
    n >>= 1u;
    if (n > 0u) { base *= base; }
  }
  return result;
}
OPTION(T) T_checked_add(T a, T b) {
  bool overflows = b > 0xffffffffu - a;
  return OPTION(T)(!overflows, overflows ? 0u : a + b);
}
OPTION(T) T_checked_sub(T a, T b) {
  bool overflows = b > a;
  return OPTION(T)(!overflows, overflows ? 0u : a - b);
}
OPTION(T) T_checked_mul(T a, T b) {
  bool overflows = T_product_overflows(a, b);
  return OPTION(T)(!overflows, overflows ? 0u : a * b);
}
OPTION(T) T_checked_div(T a, T b) {
  if (b == 0u) { return OPTION(T)(false, 0u); }
  return OPTION(T)(true, a / b);
}
OPTION(T) T_checked_rem(T a, T b) {
  if (b == 0u) { return OPTION(T)(false, 0u); }
  return OPTION(T)(true, a % b);
}
OPTION(T) T_checked_shl(T a, uint n) { return OPTION(T)(n < 32u, n < 32u ? a << n : 0u); }
OPTION(T) T_checked_shr(T a, uint n) { return OPTION(T)(n < 32u, n < 32u ? a >> n : 0u); }
OPTION(T) T_checked_next_power_of_two(T a) {
  if (a > 0x80000000u) { return OPTION(T)(false, 0u); }
  return OPTION(T)(true, a < 2u ? 1u : 2u << uint(findMSB(a - 1u)));
}
""",
    ),
    (
        "ivec2 ivec3 ivec4",
        """
T T_saturating_add_unsigned(T a, U b) { return T(EACH(S_saturating_add_unsigned(a.#, b.#))); }
T T_saturating_sub_unsigned(T a, U b) { return T(EACH(S_saturating_sub_unsigned(a.#, b.#))); }
T T_saturating_div(T a, T b) { return T(EACH(S_saturating_div(a.#, b.#))); }
T T_wrapping_div(T a, T b) { return T(EACH(S_wrapping_div(a.#, b.#))); }
OPTION(T) T_checked_add(T a, T b) {
  T sum = T(U(a) + U(b));
  bool overflows = any(lessThan((a ^ sum) & (b ^ sum), T(0)));
  return OPTION(T)(!overflows, overflows ? T(0) : sum);
}
OPTION(T) T_checked_sub(T a, T b) {
  T difference = T(U(a) - U(b));
  bool overflows = any(lessThan((a ^ b) & (a ^ difference), T(0)));
  return OPTION(T)(!overflows, overflows ? T(0) : difference);
}
OPTION(T) T_checked_add_unsigned(T a, U b) {
  bool overflows = any(greaterThan(b, U(0x7fffffffu) - U(a)));
  return OPTION(T)(!overflows, overflows ? T(0) : T(U(a) + b));
}
OPTION(T) T_checked_sub_unsigned(T a, U b) {
  bool overflows = any(greaterThan(b, U(a) - U(0x80000000u)));
  return OPTION(T)(!overflows, overflows ? T(0) : T(U(a) - b));
}
""",
    ),
    (
        "uvec2 uvec3 uvec4",
        """
T T_saturating_add_signed(T a, I b) { return T(EACH(S_saturating_add_signed(a.#, b.#))); }
OPTION(T) T_checked_add(T a, T b) {
  bool overflows = any(greaterThan(b, T(0xffffffffu) - a));
  return OPTION(T)(!overflows, overflows ? T(0u) : a + b);
}
OPTION(T) T_checked_sub(T a, T b) {
  bool overflows = any(greaterThan(b, a));
  return OPTION(T)(!overflows, overflows ? T(0u) : a - b);
}
OPTION(T) T_checked_add_signed(T a, I b) {
  T sum = a + T(b);
  bool overflows = ANY((b[#] < 0) == (sum[#] >= a[#]));
  return OPTION(T)(!overflows, overflows ? T(0u) : sum);
}
""",
    ),
    (
        "ivec2 ivec3 ivec4 uvec2 uvec3 uvec4",
        """
T T_saturating_add(T a, T b) { return T(EACH(S_saturating_add(a.#, b.#))); }
T T_saturating_sub(T a, T b) { return T(EACH(S_saturating_sub(a.#, b.#))); }
T T_saturating_mul(T a, T b) { return T(EACH(S_saturating_mul(a.#, b.#))); }
uint T_manhattan_distance(T a, T b) { return SUM(S_abs_diff(a.#, b.#)); }
OPTION(uint) T_checked_manhattan_distance(T a, T b) {
  uint sum = 0u;
  for (uint i = 0u; i < WIDTHu; i++) {
    uint part = S_abs_diff(a[i], b[i]);
    if (part > 0xffffffffu - sum) { return OPTION(uint)(false, 0u); }
    sum += part;
  }
  return OPTION(uint)(true, sum);
}
OPTION(T) T_checked_mul(T a, T b) {
  bool overflows = ANY(S_product_overflows(a[#], b[#]));
  return OPTION(T)(!overflows, overflows ? T(0) : T(U(a) * U(b)));
}
OPTION(T) T_checked_div(T a, T b) {
  if (ANY(S_quotient_is_undefined(a[#], b[#]))) { return OPTION(T)(false, T(0)); }
  return OPTION(T)(true, a / b);
}
uint T_chebyshev_distance(T a, T b) {
  uint most = 0u;
  for (uint i = 0u; i < WIDTHu; i++) { most = max(most, S_abs_diff(a[i], b[i])); }
  return most;
}
""",
    ),
    (
        "bvec2 bvec3 bvec4",
        "void T_set(inout T v, uint index, bool value) { v[index] = value; }",
    ),
    (
        "float",
        """
bool float_finite(float x) { return !isnan(x) && !isinf(x); }
float float_signum(float x) {
  return isnan(x) ? x : uintBitsToFloat((floatBitsToUint(x) & 0x80000000u) | 0x3f800000u);
}
float float_acos_approx(float v) {
  float x = abs(v);
  float below = max(1.0 - x, 0.0);
  float result = (((((((-0.0012624911 * x + 0.00667009) * x - 0.017088126) * x + 0.03089188) * x - 0.050174303) * x
    + 0.08897899) * x - 0.2145988) * x + 1.5707963) * sqrt(below);
  return v >= 0.0 ? result : 3.1415927 - result;
}
""",
    ),
    (
        "double",
        """
bool double_finite(double x) { return !isnan(x) && !isinf(x); }
double double_signum(double x) { return isnan(x) ? x : (x < 0.0 || 1.0 / x < 0.0 ? -1.0 : 1.0); }
""",
    ),
    (
        "vec2 vec3 vec4 dvec2 dvec3 dvec4",
        "T T_signum(T v) { return T(EACH(S_signum(v.#))); }",
    ),
    (
        "vec2 dvec2",
        """
T T_from_angle(S angle) { return T(cos(angle), sin(angle)); }
S T_to_angle(T v) { return atan(v.y, v.x); }
S T_angle_to(T a, T b) {
  S angle = S_acos_approx(dot(a, b) / sqrt(dot(a, a) * dot(b, b)));
  return angle * S_signum(a.x * b.y - a.y * b.x);
}
T T_perp(T v) { return T(-v.y, v.x); }
T T_rotate(T a, T b) { return T(a.x * b.x - a.y * b.y, a.y * b.x + a.x * b.y); }
T T_rotate_angle(T v, S angle) { return T_rotate(v, T_from_angle(angle)); }
T T_rotate_towards(T a, T b, S most) {
  S between = T_angle_to(a, b);
  S size = abs(between);
  return T_rotate(T_from_angle(clamp(most, size - 3.1415927, size) * S_signum(between)), a);
}
""",
    ),
    (
        "vec3 dvec3",
        """
T T_from_homogeneous(V4 v) { return v.xyz / v.w; }
V4 T_to_homogeneous(T v) { return V4(v, 1.0); }
S T_angle_to(T a, T b, T axis) { return atan(dot(cross(a, b), axis), dot(a, b)); }
T T_rotate_x(T v, S angle) {
  S s = sin(angle);
  S c = cos(angle);
  return T(v.x, v.y * c - v.z * s, v.y * s + v.z * c);
}
T T_rotate_y(T v, S angle) {
  S s = sin(angle);
  S c = cos(angle);
  return T(v.x * c + v.z * s, v.y, v.x * -s + v.z * c);
}
T T_rotate_z(T v, S angle) {
  S s = sin(angle);
  S c = cos(angle);
  return T(v.x * c - v.y * s, v.x * s + v.y * c, v.z);
}
TUPLE(T, T) T_any_orthonormal_pair(T v) {
  S side = S_signum(v.z);
  S a = -1.0 / (side + v.z);
  S b = v.x * v.y * a;
  return TUPLE(T, T)(T(1.0 + side * v.x * v.x * a, side * b, -side * v.x), T(b, side + v.y * v.y * a, -v.y));
}
T T_rotate_axis(T v, T axis, S angle) { return Q_mul_vec3(Q_from_axis_angle(axis, angle), v); }
T T_any_orthogonal_vector(T v) {
  if (abs(v.x) > abs(v.y)) { return T(-v.z, 0.0, v.x); }
  return T(0.0, v.z, -v.y);
}
T T_any_orthonormal_vector(T v) {
  S side = S_signum(v.z);
  S a = -1.0 / (side + v.z);
  return T(v.x * v.y * a, side + v.y * v.y * a, -v.y);
}
T T_rotate_towards(T a, T b, S most) {
  S between = T_angle_between(a, b);
  S angle = clamp(most, between - 3.1415927, between);
  T axis = cross(a, b);
  S scale = 1.0 / length(axis);
  if (S_finite(scale) && scale > 0.0) { axis = axis * scale; }
  else { axis = normalize(T_any_orthogonal_vector(a)); }
  return Q_mul_vec3(Q_from_axis_angle(axis, angle), a);
}
T T_slerp(T a, T b, S s) {
  S from_size = length(a);
  S to_size = length(b);
  S cosine = dot(a, b) / (from_size * to_size);
  S size = from_size + (to_size - from_size) * s;
  if (abs(cosine) < 0.9999997) {
    S theta = S_acos_approx(cosine);
    S from_weight = sin(theta * (1.0 - s));
    S to_weight = sin(theta * s);
    return (a * (size / from_size) * from_weight + b * (size / to_size) * to_weight) * (1.0 / sin(theta));
  }
  if (cosine < 0.0) {
    T axis = normalize(T_any_orthogonal_vector(a));
    return Q_mul_vec3(Q_from_axis_angle(axis, 3.1415927 * s), a) * (size / from_size);
  }
  return a * (1.0 - s) + b * s;
}
""",
    ),
    (
        "vec4 dvec4",
        "V3 T_project(T v) { return v.xyz / v.w; }",
    ),
    (
        _MATRICES,
        """
T T_abs(T m) { return T(COLUMNS(abs(m[#]))); }
T T_recip(T m) { return T(COLUMNS(C(1.0) / m[#])); }
bool T_abs_diff_eq(T a, T b, S limit) { return ALL(C_abs_diff_eq(a[#], b[#], limit)); }
bool T_is_finite(T m) { return ALL(!any(isnan(m[#])) && !any(isinf(m[#]))); }
bool T_is_nan(T m) { return ANY(any(isnan(m[#]))); }
T T_mul_diagonal_scale(T m, C scale) { return T(COLUMNS(m[#] * scale[#])); }
void T_set_row(inout T m, uint index, C row) { EVERY(m[#][index] = row[#];) }
""",
    ),
    (_MATRICES, _checked_inverse(optional=True)),
    (_MATRICES, _checked_inverse(optional=False)),
    (
        "mat2 dmat2",
        """
T T_adjugate(T m) { return T(C(m[1].y, -m[0].y), C(-m[1].x, m[0].x)); }
""",
    ),
    (
        "mat3 dmat3",
        """
T T_adjugate(T m) {
  return transpose(T(cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1])));
}
""",
    ),
    # Each row pair supplies the 2x2 minors of columns zw, zw, yw and yz.
    # Expanding along the first remaining column gives four cofactors at once.
    (
        "mat4 dmat4",
        """
C T_minors(C a, C b) { return a.zzyy * b.wwwz - a.wwwz * b.zzyy; }
T T_adjugate(T m) {
  T rows = transpose(m);
  C x = rows[0];
  C y = rows[1];
  C z = rows[2];
  C w = rows[3];
  C xy = T_minors(x, y);
  C xz = T_minors(x, z);
  C xw = T_minors(x, w);
  C yz = T_minors(y, z);
  C yw = T_minors(y, w);
  C zw = T_minors(z, w);
  C signs = C(1.0, -1.0, 1.0, -1.0);
  return T((y.yxxx * zw - z.yxxx * yw + w.yxxx * yz) * signs,
           (x.yxxx * zw - z.yxxx * xw + w.yxxx * xz) * -signs,
           (x.yxxx * yw - y.yxxx * xw + w.yxxx * xy) * signs,
           (x.yxxx * yz - y.yxxx * xz + z.yxxx * xy) * -signs);
}
""",
    ),
    (
        "mat2 dmat2",
        """
T T_from_scale_angle(C scale, S angle) {
  S s = sin(angle);
  S c = cos(angle);
  return T(C(c * scale.x, s * scale.x), C(-s * scale.y, c * scale.y));
}
T T_from_angle(S angle) {
  S s = sin(angle);
  S c = cos(angle);
  return T(C(c, s), C(-s, c));
}
T T_from_mat3_minor(M3 m, uint i, uint j) {
  uint c0 = i == 0u ? 1u : 0u;
  uint c1 = i == 2u ? 1u : 2u;
  uint r0 = j == 0u ? 1u : 0u;
  uint r1 = j == 2u ? 1u : 2u;
  return T(C(m[c0][r0], m[c0][r1]), C(m[c1][r0], m[c1][r1]));
}
""",
    ),
    (
        "mat3 dmat3",
        """
T T_from_quat(Q q) {
  S x2 = q.x + q.x;
  S y2 = q.y + q.y;
  S z2 = q.z + q.z;
  S xx = q.x * x2;
  S xy = q.x * y2;
  S xz = q.x * z2;
  S yy = q.y * y2;
  S yz = q.y * z2;
  S zz = q.z * z2;
  S wx = q.w * x2;
  S wy = q.w * y2;
  S wz = q.w * z2;
  return T(C(1.0 - (yy + zz), xy + wz, xz - wy), C(xy - wz, 1.0 - (xx + zz), yz + wx),
    C(xz + wy, yz - wx, 1.0 - (xx + yy)));
}
T T_from_axis_angle(V3 axis, S angle) {
  S s = sin(angle);
  S c = cos(angle);
  V3 turned = axis * s;
  S rest = 1.0 - c;
  S xy = axis.x * axis.y * rest;
  S xz = axis.x * axis.z * rest;
  S yz = axis.y * axis.z * rest;
  return T(C(axis.x * axis.x * rest + c, xy + turned.z, xz - turned.y),
    C(xy - turned.z, axis.y * axis.y * rest + c, yz + turned.x),
    C(xz + turned.y, yz - turned.x, axis.z * axis.z * rest + c));
}
T T_from_rotation_x(S angle) {
  S s = sin(angle);
  S c = cos(angle);
  return T(C(1.0, 0.0, 0.0), C(0.0, c, s), C(0.0, -s, c));
}
T T_from_rotation_y(S angle) {
  S s = sin(angle);
  S c = cos(angle);
  return T(C(c, 0.0, -s), C(0.0, 1.0, 0.0), C(s, 0.0, c));
}
T T_from_rotation_z(S angle) {
  S s = sin(angle);
  S c = cos(angle);
  return T(C(c, s, 0.0), C(-s, c, 0.0), C(0.0, 0.0, 1.0));
}
T T_from_angle(S angle) { return T_from_rotation_z(angle); }
T T_from_translation(V2 offset) { return T(C(1.0, 0.0, 0.0), C(0.0, 1.0, 0.0), C(offset, 1.0)); }
T T_from_scale(V2 scale) { return T(C(scale.x, 0.0, 0.0), C(0.0, scale.y, 0.0), C(0.0, 0.0, 1.0)); }
T T_from_scale_angle_translation(V2 scale, S angle, V2 offset) {
  S s = sin(angle);
  S c = cos(angle);
  return T(C(c * scale.x, s * scale.x, 0.0), C(-s * scale.y, c * scale.y, 0.0), C(offset, 1.0));
}
T T_from_mat4_minor(M4 m, uint i, uint j) {
  uint c0 = i == 0u ? 1u : 0u;
  uint c1 = i <= 1u ? 2u : 1u;
  uint c2 = i == 3u ? 2u : 3u;
  uint r0 = j == 0u ? 1u : 0u;
  uint r1 = j <= 1u ? 2u : 1u;
  uint r2 = j == 3u ? 2u : 3u;
  return T(C(m[c0][r0], m[c0][r1], m[c0][r2]), C(m[c1][r0], m[c1][r1], m[c1][r2]),
    C(m[c2][r0], m[c2][r1], m[c2][r2]));
}
""",
    ),
    (
        "mat4 dmat4",
        """
T T_from_mat3_translation(M3 m, V3 offset) {
  return T(C(m[0], 0.0), C(m[1], 0.0), C(m[2], 0.0), C(offset, 1.0));
}
T T_from_translation(V3 offset) {
  return T(C(1.0, 0.0, 0.0, 0.0), C(0.0, 1.0, 0.0, 0.0), C(0.0, 0.0, 1.0, 0.0), C(offset, 1.0));
}
T T_from_scale(V3 scale) {
  return T(C(scale.x, 0.0, 0.0, 0.0), C(0.0, scale.y, 0.0, 0.0), C(0.0, 0.0, scale.z, 0.0), C(0.0, 0.0, 0.0, 1.0));
}
TUPLE(V3, Q, V3) T_to_scale_rotation_translation(T m) {
  M3 r = M3(m);
  V3 scale = V3(length(r[0]) * S_signum(determinant(r)), length(r[1]), length(r[2]));
  V3 inverse_scale = 1.0 / scale;
  Q rotation = Q_from_rotation_axes(r[0] * inverse_scale.x, r[1] * inverse_scale.y, r[2] * inverse_scale.z);
  return TUPLE(V3, Q, V3)(scale, rotation, m[3].xyz);
}
T T_from_quat(Q q) { return T_from_mat3_translation(M3_from_quat(q), V3(0.0)); }
T T_from_axis_angle(V3 axis, S angle) { return T_from_mat3_translation(M3_from_axis_angle(axis, angle), V3(0.0)); }
T T_from_rotation_x(S angle) { return T_from_mat3_translation(M3_from_rotation_x(angle), V3(0.0)); }
T T_from_rotation_y(S angle) { return T_from_mat3_translation(M3_from_rotation_y(angle), V3(0.0)); }
T T_from_rotation_z(S angle) { return T_from_mat3_translation(M3_from_rotation_z(angle), V3(0.0)); }
T T_from_rotation_translation(Q q, V3 offset) { return T_from_mat3_translation(M3_from_quat(q), offset); }
T T_from_scale_rotation_translation(V3 scale, Q q, V3 offset) {
  M3 m = M3_from_quat(q);
  return T(C(m[0] * scale.x, 0.0), C(m[1] * scale.y, 0.0), C(m[2] * scale.z, 0.0), C(offset, 1.0));
}
V3 T_project_point3(T m, V3 v) {
  C result = m * C(v, 1.0);
  return result.xyz / result.w;
}
""",
    ),
    (
        "quat dquat",
        """
bool T_is_normalized(T q) { return abs(dot(q, q) - 1.0) <= 0.0002; }
bool T_abs_diff_eq(T a, T b, S limit) { return all(lessThanEqual(abs(a - b), V4(limit))); }
bool T_is_finite(T q) { return !any(isnan(q)) && !any(isinf(q)); }
bool T_is_near_identity(T q) { return abs(q.w) > NEAR_IDENTITY; }
T T_inverse(T q) { return T_conjugate(q); }
S T_length_squared(T q) { return dot(q, q); }
T T_conjugate(T q) { return V4(-q.x, -q.y, -q.z, q.w); }
T T_from_axis_angle(V3 axis, S angle) { return V4(axis * sin(angle * 0.5), cos(angle * 0.5)); }
T T_from_scaled_axis(V3 v) {
  S angle = length(v);
  if (angle == 0.0) { return V4(0.0, 0.0, 0.0, 1.0); }
  return T_from_axis_angle(v / angle, angle);
}
T T_from_rotation_x(S angle) { return V4(sin(angle * 0.5), 0.0, 0.0, cos(angle * 0.5)); }
T T_from_rotation_y(S angle) { return V4(0.0, sin(angle * 0.5), 0.0, cos(angle * 0.5)); }
T T_from_rotation_z(S angle) { return V4(0.0, 0.0, sin(angle * 0.5), cos(angle * 0.5)); }
T T_from_rotation_axes(V3 x, V3 y, V3 z) {
  if (z.z <= 0.0) {
    S difference = y.y - x.x;
    S below = 1.0 - z.z;
    if (difference <= 0.0) {
      S square = below - difference;
      S scale = 0.5 / sqrt(square);
      return V4(square * scale, (x.y + y.x) * scale, (x.z + z.x) * scale, (y.z - z.y) * scale);
    }
    S square_y = below + difference;
    S scale_y = 0.5 / sqrt(square_y);
    return V4((x.y + y.x) * scale_y, square_y * scale_y, (y.z + z.y) * scale_y, (z.x - x.z) * scale_y);
  }
  S total = y.y + x.x;
  S above = 1.0 + z.z;
  if (total <= 0.0) {
    S square_z = above - total;
    S scale_z = 0.5 / sqrt(square_z);
    return V4((x.z + z.x) * scale_z, (y.z + z.y) * scale_z, square_z * scale_z, (x.y - y.x) * scale_z);
  }
  S square_w = above + total;
  S scale_w = 0.5 / sqrt(square_w);
  return V4((y.z - z.y) * scale_w, (z.x - x.z) * scale_w, (x.y - y.x) * scale_w, square_w * scale_w);
}
T T_from_mat3(M3 m) { return T_from_rotation_axes(m[0], m[1], m[2]); }
TUPLE(V3, S) T_to_axis_angle(T q) {
  S size = length(q.xyz);
  if (size >= 0.00000001) { return TUPLE(V3, S)(q.xyz / size, 2.0 * atan(size, q.w)); }
  return TUPLE(V3, S)(V3(1.0, 0.0, 0.0), 0.0);
}
T T_from_mat4(M4 m) { return T_from_rotation_axes(m[0].xyz, m[1].xyz, m[2].xyz); }
T T_from_rotation_arc(V3 a, V3 b) {
  S cosine = dot(a, b);
  if (cosine > NEARLY_ONE) { return V4(0.0, 0.0, 0.0, 1.0); }
  if (cosine < -NEARLY_ONE) { return T_from_axis_angle(V3_any_orthonormal_vector(a), 3.1415927); }
  return normalize(V4(cross(a, b), 1.0 + cosine));
}
T T_from_rotation_arc_colinear(V3 a, V3 b) {
  if (dot(a, b) < 0.0) { return T_from_rotation_arc(a, -b); }
  return T_from_rotation_arc(a, b);
}
T T_from_rotation_arc_2d(V2 a, V2 b) {
  S cosine = dot(a, b);
  if (cosine > NEARLY_ONE) { return V4(0.0, 0.0, 0.0, 1.0); }
  if (cosine < -NEARLY_ONE) { return V4(0.0, 0.0, 1.0, 0.0); }
  S z = a.x * b.y - b.x * a.y;
  S w = 1.0 + cosine;
  S scale = 1.0 / sqrt(z * z + w * w);
  return V4(0.0, 0.0, z * scale, w * scale);
}
V3 T_to_scaled_axis(T q) {
  S size = length(q.xyz);
  if (size >= 0.00000001) { return q.xyz / size * (2.0 * atan(size, q.w)); }
  return V3(0.0);
}
S T_angle_between(T a, T b) { return S_acos_approx(abs(dot(a, b))) * 2.0; }
T T_lerp_impl(T a, T b, S s) { return normalize(a * (1.0 - s) + b * s); }
T T_lerp(T a, T b, S s) { return T_lerp_impl(a, b * (dot(a, b) >= 0.0 ? 1.0 : -1.0), s); }
T T_slerp_impl(T a, T b, S cosine, S s) {
  if (abs(cosine) > 0.99999988) { return T_lerp_impl(a, b, s); }
  S theta = S_acos_approx(cosine);
  return (a * sin(theta * (1.0 - s)) + b * sin(theta * s)) * (1.0 / sin(theta));
}
T T_slerp(T a, T b, S s) {
  S cosine = dot(a, b);
  if (cosine < 0.0) { return T_slerp_impl(a, -b, -cosine, s); }
  return T_slerp_impl(a, b, cosine, s);
}
T T_slerp_long(T a, T b, S s) { return T_slerp_impl(a, b, dot(a, b), s); }
T T_rotate_towards(T a, T b, S most) {
  S angle = T_angle_between(a, b);
  if (angle <= 0.0001) { return b; }
  return T_slerp(a, b, clamp(most / angle, -1.0, 1.0));
}
V3 T_mul_vec3(T q, V3 v) {
  V3 b = q.xyz;
  return v * (q.w * q.w - dot(b, b)) + b * (dot(v, b) * 2.0) + cross(b, v) * (q.w * 2.0);
}
T T_mul_quat(T a, T b) {
  return V4(a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y, a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
    a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w, a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z);
}
""",
    ),
)

_COMPONENTS = "xyzw"
_NAME = re.compile(r"[A-Za-z_]\w*")
_TEMPLATE_NAMES = r"M2|M3|M4|V2|V3|V4|T|S|B|U|I|C|Q"
_TOKEN = re.compile(rf"\b({_TEMPLATE_NAMES})(?=\b|_)")
# A function runs from an unindented return type and name to the ``}`` at the end of its line or on a line of its own.
_FUNCTION = re.compile(
    r"^(?P<result>\w+|(?:TUPLE|OPTION)\([^()]*\)) (?P<name>\w+)\((?P<parameters>[^)]*)\) \{(?:.*\}$|\n(?:(?!\}).*\n)+\}$)",
    re.M,
)
_TUPLE = re.compile(r"\bTUPLE\(([^()]*)\)")
_OPTION = re.compile(r"\bOPTION\(([^()]*)\)")
_MACRO = re.compile(r"\b(EACH|COLUMNS|ALL|ANY|EVERY|BITS|SUM)\(")
_BINARY32_ONLY = re.compile(r"\b(?:sin|cos|atan|floatBitsToUint|double_acos_approx)\(")
_QUATERNIONS = {"quat": "vec4", "dquat": "dvec4"}


class GlamFunction(NamedTuple):
    """A CrossGL function: its result type, its parameters' types and its text.

    ``quat`` stands for a quaternion, and ``TUPLE(float, vec3)`` for the structure of a Rust tuple and
    ``OPTION(float)`` for the one of an ``Option``.
    """

    name: str
    result: str
    parameters: tuple[str, ...]
    text: str
    calls: frozenset[str]


def _closing(text, start):
    """The position of the parenthesis that closes the one before ``start``."""
    depth, position = 1, start
    while depth:
        depth += {"(": 1, ")": -1}.get(text[position], 0)
        position += 1
    return position - 1


def _expand(text, width):
    """``text`` with its per-component and per-column macros written out for ``width``."""
    while (match := _MACRO.search(text)) is not None:
        end = _closing(text, match.end())
        body, macro = text[match.end() : end], match[1]
        keys = _COMPONENTS[:width] if macro in {"EACH", "BITS", "SUM"} else range(width)
        parts = [body.replace("#", str(key)) for key in keys]
        if macro == "BITS":
            parts = [f"({part} << {n}u)" for n, part in enumerate(parts)]
        joined = {
            "ALL": " && ",
            "ANY": " || ",
            "EVERY": " ",
            "BITS": " | ",
            "SUM": " + ",
        }
        text = (
            text[: match.start()]
            + joined.get(macro, ", ").join(parts)
            + text[end + 1 :]
        )
    return text


def _type_names(type_name):
    """What the template names stand for in a function of ``type_name``."""
    scalars = {"i": "int", "u": "uint", "b": "bool", "d": "double"}
    scalar = scalars.get(type_name[0], "float")
    prefix = "d" if scalar == "double" else ""
    width = int(type_name[-1]) if type_name[-1].isdigit() else 4
    names = {"T": type_name, "S": scalar, "B": f"bvec{width}", "U": f"uvec{width}"}
    names["I"] = f"ivec{width}"
    names["C"] = f"{prefix}vec{width}"
    names["Q"] = f"{prefix}quat"
    integer = type_name[0] if scalar in {"int", "uint"} else prefix
    for size in (2, 3, 4):
        names[f"V{size}"] = f"{integer}vec{size}"
        names[f"M{size}"] = f"{prefix}mat{size}"
    return names, width


def _elements(types):
    return [name.strip() for name in types.split(",")]


def _parse(text):
    """The functions of a CrossGL text whose types may be ``quat``."""
    for match in _FUNCTION.finditer(text):
        parameters = tuple(
            parameter.split()[-2]
            for parameter in match["parameters"].split(",")
            if parameter.strip()
        )
        body = match[0]
        for quaternion, vector in _QUATERNIONS.items():
            body = re.sub(rf"\b{quaternion}\b", vector, body)
        body = _TUPLE.sub(lambda types: tuple_struct_name(_elements(types[1])), body)
        body = _OPTION.sub(
            lambda types: variant_struct_name("Option", _elements(types[1])), body
        )
        calls = frozenset(_NAME.findall(body)) - {match["name"]}
        yield GlamFunction(match["name"], match["result"], parameters, body, calls)


@functools.lru_cache(maxsize=None)
def glam_functions():
    """Every function of :data:`TEMPLATES` by name, without those that need an operation ``double`` lacks."""
    functions = {}
    for types, template in TEMPLATES:
        for type_name in types.split():
            names, width = _type_names(type_name)
            text = _expand(template.strip(), width).replace("WIDTH", str(width))
            text = text.replace(
                "NEAR_IDENTITY",
                "0.99999999999999" if names["S"] == "double" else "0.999999",
            ).replace("NEARLY_ONE", "0.99999976")
            text = _TOKEN.sub(lambda match, names=names: names[match[1]], text)
            for function in _parse(text):
                functions[function.name] = function
    for text in integer_texts():
        functions.update((function.name, function) for function in _parse(text))
    return _without_missing_operations(functions)


def _without_missing_operations(functions):
    """``functions`` without the ``double`` ones that call, directly or not, an operation CrossGL has for ``float``."""
    known = set(functions)
    unsupported = {
        name
        for name, function in functions.items()
        if re.search(r"\bd(?:ouble|vec|mat|quat)", function.text)
        and _BINARY32_ONLY.search(function.text)
    }
    while True:
        callers = {
            name for name in known - unsupported if functions[name].calls & unsupported
        }
        if not callers:
            break
        unsupported |= callers
    return {name: functions[name] for name in functions if name not in unsupported}


# glam's ``EulerRot`` (src/euler.rs): the axes the angles turn about, in the order of the names. ``Ex`` marks the
# orders whose axes stay fixed.
_EULER_ORDER = re.compile(r"^([XYZ])([XYZ])([XYZ])(Ex)?$")
_AXES = {"X": 0, "Y": 1, "Z": 2}


def euler_function(type_name, order):
    """``type_name``'s ``from_euler`` for the rotation order glam names ``order``, or ``None``."""
    match = _EULER_ORDER.match(order)
    if match is None or type_name not in {"mat3", "mat4", "quat"}:
        return None
    first, middle, last, fixed = match.groups()
    if first == middle or middle == last:
        return None
    angles = ["a", "b", "c"]
    if fixed:
        # glam reads an order whose axes stay fixed as the moving one with the axes and the angles reversed.
        first, last = last, first
        angles.reverse()
    i, j = _AXES[first], _AXES[middle]
    k = 3 - i - j
    even = j == (i + 1) % 3
    name = f"{type_name}_from_euler_{order.lower()}"
    if type_name == "mat4":
        text = f"mat4 {name}(float a, float b, float c) {{ return mat4(mat3_from_euler_{order.lower()}(a, b, c)); }}"
    else:
        write = _euler_quaternion if type_name == "quat" else _euler_matrix
        lines = write((i, j, k), angles, even, first == last)
        result = "vec4" if type_name == "quat" else "mat3"
        text = f"{result} {name}(float a, float b, float c) {{\n{lines}\n}}"
    calls = frozenset(_NAME.findall(text)) - {name}
    return GlamFunction(name, type_name, ("float",) * 3, text, calls)


def to_euler_function(type_name, order):
    """``type_name``'s ``to_euler`` for the rotation order glam names ``order``, or ``None``."""
    match = _EULER_ORDER.match(order)
    if match is None or type_name not in {"mat3", "mat4", "quat"}:
        return None
    first, middle, last, fixed = match.groups()
    if first == middle or middle == last:
        return None
    result = "TUPLE(float, float, float)"
    struct = tuple_struct_name(["float"] * 3)
    suffix = f"to_euler_{order.lower()}"
    name = f"{type_name}_{suffix}"
    if type_name != "mat3":
        parameter = "vec4" if type_name == "quat" else "mat4"
        matrix = "mat3_from_quat(value)" if type_name == "quat" else "mat3(value)"
        text = (
            f"{struct} {name}({parameter} value) {{ return mat3_{suffix}({matrix}); }}"
        )
    else:
        repeated = first == last
        if fixed:
            first, last = last, first
        i, j = _AXES[first], _AXES[middle]
        k = 3 - i - j
        if repeated:
            across = f"m[{i}][{j}] * m[{i}][{j}] + m[{i}][{k}] * m[{i}][{k}]"
            outer = (
                f"atan(m[{i}][{j}], m[{i}][{k}])",
                f"atan(m[{j}][{i}], -m[{k}][{i}])",
            )
            inner = f"atan(size, m[{i}][{i}])"
        else:
            across = f"m[{i}][{i}] * m[{i}][{i}] + m[{j}][{i}] * m[{j}][{i}]"
            outer = (
                f"atan(m[{k}][{j}], m[{k}][{k}])",
                f"atan(m[{j}][{i}], m[{i}][{i}])",
            )
            inner = f"atan(-m[{k}][{i}], size)"
        sign = "-" if j == (i + 1) % 3 else ""
        angles = [f"{sign}x", f"{sign}y", f"{sign}z"]
        if fixed:
            angles.reverse()
        text = f"""{struct} {name}(mat3 m) {{
  float size = sqrt({across});
  float x = atan(-m[{j}][{k}], m[{j}][{j}]);
  float y = {inner};
  float z = 0.0;
  if (size > 0.0000019073486) {{
    x = {outer[0]};
    z = {outer[1]};
  }}
  return {struct}({', '.join(angles)});
}}"""
    calls = frozenset(_NAME.findall(text)) - {name}
    return GlamFunction(name, result, (type_name,), text, calls)


def called_function(name):
    """The library function ``name``, or ``None``."""
    function = glam_functions().get(name)
    for part, write in (
        ("_from_euler_", euler_function),
        ("_to_euler_", to_euler_function),
    ):
        if function is None and part in name:
            type_name, order = name.split(part)
            axes = order[:3].upper()
            return write(type_name, axes + ("Ex" if order.endswith("ex") else ""))
    return function


def _sines(angles):
    """The sines and cosines of the three angles, and the products of those of the first and the last."""
    lines = [
        f"  float {function}{letter} = {name}({angle});"
        for letter, angle in zip("ijh", angles)
        for function, name in (("s", "sin"), ("c", "cos"))
    ]
    lines += [
        f"  float {name} = {name[0]}i * {name[1]}h;"
        for name in ("cc", "cs", "sc", "ss")
    ]
    return lines


def _euler_matrix(axes, angles, even, repeated):
    sign = "-" if even else ""
    lines = _sines([f"{sign}{angle}" for angle in angles])
    if repeated:
        elements = [
            ["cj", "sj * si", "sj * ci"],
            ["sj * sh", "-cj * ss + cc", "-cj * cs - sc"],
            ["-sj * ch", "cj * sc + cs", "cj * cc - ss"],
        ]
    else:
        elements = [
            ["cj * ch", "sj * sc - cs", "sj * cc + ss"],
            ["cj * sh", "sj * ss + cc", "sj * cs - sc"],
            ["-sj", "cj * si", "cj * ci"],
        ]
    columns = [
        "vec3("
        + ", ".join(elements[axes.index(column)][axes.index(row)] for row in range(3))
        + ")"
        for column in range(3)
    ]
    return "\n".join([*lines, f"  return mat3({', '.join(columns)});"])


def _euler_quaternion(axes, angles, even, repeated):
    angles = [angles[0], f"-{angles[1]}" if even else angles[1], angles[2]]
    lines = _sines([f"{angle} * 0.5" for angle in angles])
    sign = "-" if even else ""
    if repeated:
        parts = [
            "cj * (cs + sc)",
            f"{sign}(sj * (cc + ss))",
            "sj * (cs - sc)",
            "cj * (cc - ss)",
        ]
    else:
        parts = [
            "cj * sc - sj * cs",
            f"{sign}(cj * ss + sj * cc)",
            "cj * cs - sj * sc",
            "cj * cc + sj * ss",
        ]
    ordered = [parts[axes.index(axis)] for axis in range(3)]
    return "\n".join([*lines, f"  return vec4({', '.join([*ordered, parts[3]])});"])
