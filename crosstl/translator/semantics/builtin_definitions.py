"""CrossGL definitions of built-in functions, for the targets whose language does not have them.

GLSL 4.60 section 8 defines most of these functions by a formula, and HLSL and MSL the others. CUDA, HIP, OpenCL C,
Rust and Mojo lack most of them and the shading languages a few; :data:`MISSING` lists what each target lacks.
:func:`define_builtin_functions` replaces a call by a call of a CrossGL helper function that computes the formula,
and adds the helper to the program once, ahead of the program's functions.

- Bit fields: ``bitfieldExtract`` and ``bitfieldInsert`` give 0 and ``base`` for ``bits`` = 0, and take a field that
  ends at bit 32. ``findLSB`` and ``findMSB`` count the bits of a mask, and give -1 where there is no such bit.
  Only Metal and OpenCL have the bit fields of other than 32-bit integers. Elsewhere those of 8- and 16-bit ones are
  computed in 32 bits and converted back, and those of 64-bit ones by shifts.
- Extended arithmetic: ``uaddCarry``, ``usubBorrow``, ``umulExtended`` and ``imulExtended``. The high half is
  ``mulhi``, which :mod:`.fixed_width_math` defines after this pass.
- Packing: the ``pack`` and ``unpack`` functions of section 8.4. A normalized value rounds to the nearest integer. A
  binary16 value rounds to the nearest one, ties to even, from the bits, so subnormal values, infinities and NaN
  are right in every target.
- Common functions: ``degrees``, ``radians``, ``smoothstep``, ``sign``, ``faceforward``, ``distance``, ``modf``,
  ``frexp``, ``ldexp``, ``mix`` with a ``bool`` selector, and MSL's and HLSL's ``rcp``, ``mad``, ``sincos``,
  ``fmin``, ``fmax`` and ``rint``. ``fmin`` and ``fmax`` return the other operand where one is NaN. ``ldexp`` scales
  in steps that do not round before the last one. Metal's and Slang's ``min3``, ``max3``, ``median3``, their ``fmin3``
  forms and ``divide`` are defined as MSL 4.1 sections 6.4 and 6.5 do.
- Functions of ``double`` operands that a target declares for ``float`` only (:mod:`.double_definitions`).
- C's math functions that no shading language has, from ``cbrt`` to ``tgamma`` (:mod:`.special_functions`, and
  :mod:`.special_binary64` for ``double``).
- Vector relations: ``lessThan`` to ``notEqual`` and ``not``.
- ``outerProduct``, a matrix from its columns.

Most helpers compute one component and a second helper applies them to each component of a vector. A scalar operand
beside a vector is widened first, as GLSL's ``genType, float`` overloads define. A call of a function the program
defines itself under one of these names is left alone, and so is a call whose operand types are unknown or that no
definition here takes, which the target then refuses by name.
"""

from __future__ import annotations

import functools
import re

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .double_definitions import (
    DOUBLE_COMPONENTS,
    DOUBLE_GEOMETRY,
    HLSL_DOUBLES,
    double_geometry,
)
from .half_helpers import helper_source as half_helper_source
from .helpers import HELPER_MARK, is_helper
from .hub_types import (
    BOOL,
    FLOAT32,
    INT32,
    UINT32,
    HubType,
    arithmetic_result,
    call_name,
    iter_functions,
)
from .integer_types import replace_call
from .metal_packed_colors import METAL_PACKS, metal_pack_definition
from .rewrite import call, clone, is_pure, iter_subtree_nodes
from .rule_table import LIBM_INTRINSICS
from .scoped_walk import ScopedWalker
from .special_binary64 import SHARED_BINARY64, SPECIAL_BINARY64
from .special_functions import CORE_FUNCTIONS, SPECIAL_FUNCTIONS
from .wide_bit_casts import DOUBLE_WORDS, WIDE_BIT_CASTS

__all__ = [
    "BuiltinDefinitionError",
    "MISSING",
    "PREFIX",
    "SOFTWARE_DOUBLES",
    "define_builtin_functions",
]

PREFIX = "cgl_rule_builtin_"
# The helpers that write a parameter, whose calls :func:`.hub_types.is_pure_callee` must not take for pure ones.
_WRITING_PREFIX = PREFIX + "out_"
_MARK = "builtin_definitions"
_LANES = "xyzw"

_FIELDS = "bitfieldExtract bitfieldInsert"
_EXTENDED = "uaddCarry usubBorrow umulExtended imulExtended"
_PACKS = (
    "packHalf2x16 unpackHalf2x16 packSnorm2x16 packUnorm2x16 packSnorm4x8 packUnorm4x8 "
    "unpackSnorm2x16 unpackUnorm2x16 unpackSnorm4x8 unpackUnorm4x8"
)
_RELATIONS = "lessThan lessThanEqual greaterThan greaterThanEqual equal notEqual"
# Metal has these alone, and Metal and Slang the three-operand functions.
_METAL = f"distance_squared length_squared signbit {' '.join(METAL_PACKS)}"
_THREE = "min3 max3 median3 fmin3 fmax3 fmedian3 divide"
_PARTS = "remquo remquof sincospi sincospif"
_SPECIAL = f"cbrt expm1 log1p erf erfc lgamma tgamma hypot remainder logb {_PARTS}"
_BESSEL = "j0 j1 y0 y1"
_LONG_BITS = "doubleBitsToLong longBitsToDouble"
_WORD_PAIRS = "packDouble2x32 unpackDouble2x32"
_WIDE_BITS = "findLSB.64 findMSB.64 bitfieldReverse.64"
_SIZED_FIELDS = " ".join(
    f"{name}.{form}" for name in _FIELDS.split() for form in ("n", "64")
)
_ARC = "asinpi acospi atanpi atan2pi"
_HALF_CASTS = "asuint16 asint16 asfloat16"
_LONG_BITS_VECTORS = "doubleBitsToLong.v longBitsToDouble.v"
_CUDA = f"{_HALF_CASTS} {_LONG_BITS_VECTORS} {_WORD_PAIRS} {_THREE} select degrees radians rcp smoothstep.v isfinite.v tanpi {_ARC} {_FIELDS} {_EXTENDED} {_PACKS}"


def _names(text):
    return frozenset(text.split())


# Target -> the functions it lacks. ``.v`` stands for the calls with vector operands only,
# ``.d`` for those with ``double`` operands, ``.64`` for those with 64-bit integers, ``.n`` for those with 8- and
# 16-bit integers, ``.u`` for those with unsigned integers and ``.h`` for those with ``half`` operands.
MISSING = {
    "cuda": _names(_CUDA),
    "hip": _names(_CUDA),
    "opencl": _names(
        f"{_THREE} rcp findLSB findMSB {_EXTENDED} {_PACKS} {_WORD_PAIRS} modf frexp sincos remquof sincospi sincospif {_BESSEL}"
    ),
    "rust": _names(
        f"{_THREE} {_LONG_BITS_VECTORS} roundEven rint findLSB findMSB {_FIELDS} {_EXTENDED} faceforward outerProduct not modf frexp ldexp "
        f"fmin fmax tanpi {_ARC} {_SPECIAL} {_BESSEL}"
    ),
    "slang": _names(
        f"{_LONG_BITS} sinpi cospi tanpi {_ARC} {_EXTENDED} {_SPECIAL} {_BESSEL}"
    ),
    "wgsl": _names(
        f"{_THREE} rcp rint mad sincos tanpi {_ARC} {_EXTENDED} {_SPECIAL} {_BESSEL}"
    ),
    "vulkan": _names(
        f"{_THREE} {_LONG_BITS} rcp rint mad sincos tanpi {_ARC} {_SPECIAL} {_BESSEL}"
    ),
    "opengl": _names(
        f"{_THREE} {_HALF_CASTS} {_LONG_BITS} modf sincos tanpi {_ARC} {_SPECIAL} {_BESSEL}"
    ),
    "directx": _names(f"{_THREE} {_LONG_BITS} fma tanpi {_ARC} {_SPECIAL} {_BESSEL}"),
    "metal": _names(f"rcp mad {_ARC} {_SPECIAL} {_BESSEL}"),
    "mojo": _names(
        f"{_THREE} sign rint fmin fmax mad {_FIELDS} {_EXTENDED} {_PACKS} distance faceforward {_RELATIONS} not "
        f"sincos smoothstep.v mix.b select tanpi {_ARC} {_WORD_PAIRS} {_PARTS} {_BESSEL}"
    ),
}

for _target in ("mojo", "opencl", "rust"):
    MISSING[_target] |= {"fabs"}
for _target in ("metal", "mojo", "opengl", "rust", "vulkan"):
    MISSING[_target] |= _names(f"bitCount.64 {_WIDE_BITS}")
MISSING["opencl"] |= _names(_WIDE_BITS)
# DXC writes no SPIR-V for ``firstbithigh`` and ``firstbitlow`` of 64-bit integers.
MISSING["directx"] |= _names("findLSB.64 findMSB.64")
# slangc takes the operand of ``abs(uint)`` for a signed one.
for _target in ("cuda", "hip", "opengl", "rust", "slang", "vulkan"):
    MISSING[_target] |= {"abs.u"}
for _target in ("directx", "vulkan", "wgsl"):
    MISSING[_target] |= {"frexp.h", "modf.h"}
# slangc's frexp of a subnormal half gives too large a fraction.
MISSING["slang"] |= {"frexp.h"}
for _target in MISSING:
    if _target != "metal":
        MISSING[_target] |= {"isnormal"}
    if _target not in ("metal", "opencl"):
        MISSING[_target] |= _names(_SIZED_FIELDS)
    if _target != "mojo":
        MISSING[_target] |= {"scalb", "divmodQuotient", "divmodRemainder"}
    if _target != "metal":
        MISSING[_target] |= _names(_METAL)
    if _target != "opengl":
        MISSING[_target] |= WIDE_BIT_CASTS.keys()
MISSING["directx"] |= HLSL_DOUBLES
for _target in ("opengl", "vulkan"):
    MISSING[_target] |= _names("degrees.d radians.d")
for _target in ("directx", "mojo", "opengl", "rust", "slang", "vulkan"):
    MISSING[_target] |= {"exp10.d"}
# The WGSL generator writes these itself, the sign bit as a test of one bit.
MISSING["wgsl"] -= _names("signbit fmin3 fmax3")

for _target in ("opencl", "rust"):
    MISSING[_target] |= {"frexp.f"}

# The functions of ``double`` that :mod:`.software_doubles` needs a definition of, whatever the target has for ``float``.
SOFTWARE_DOUBLES = "software-double"
MISSING[SOFTWARE_DOUBLES] = _names(
    f"{_LONG_BITS} {_THREE} rcp mad smoothstep modf frexp ldexp sincos sincospi remquo mix.d "
    f"sinpi cospi tanpi {_ARC} lgamma tgamma remainder logb {_BESSEL} signbit isfinite isnormal"
) | {*DOUBLE_COMPONENTS, *DOUBLE_GEOMETRY, *WIDE_BIT_CASTS} - {"isnan.d", "isinf.d"}

# Targets with a way to compute a function in the order it is written, which the error bounds of
# :mod:`.special_functions` rest on. WGSL and Mojo have none.
PRECISE_TARGETS = frozenset(
    {"cuda", "directx", "hip", "metal", "opengl", "rust", "slang", "vulkan"}
)

# The definitions of one component: (the kinds of ``T``, the result type, the parameters, the body). ``T`` is the
# type of the operands, ``I`` and ``U`` are the 32-bit integers and ``B`` is ``bool``. A parameter of a lower-case
# type is one value for all components, and ``{p}`` is the prefix of the helpers.
_F = "f"
_ROUND_EVEN = """
    T whole = floor(x);
    T part = x - whole;
    if (part > T(0.5) || (part == T(0.5) && whole - T(2.0) * floor(whole * T(0.5)) != T(0.0))) {
        whole = $ROUND_UP;
    }
    return $SIGNED(whole);"""
# The least or greatest of three operands, without the NaNs among them.
_NUMBER = """
    T rest = y != y ? z : (z != z ? y : {0}(y, z));
    return x != x ? rest : (rest != rest ? x : {0}(x, rest));"""
_COMPONENTS = {
    "degrees": (_F, "T", "T x", "return x * T(57.29577951308232);"),
    "radians": (_F, "T", "T x", "return x * T(0.017453292519943295);"),
    "rcp": (_F, "T", "T x", "return T(1.0) / x;"),
    "mad": ("fiu", "T", "T a, T b, T c", "return a * b + c;"),
    # A half mad in DXIL can round a binary32 sum onto a half midpoint.
    # Compute the exact binary16 result before narrowing back to half.
    "fma": (
        "f16",
        "T",
        "T x, T y, T z",
        "return T({p}half_fma(float(x), float(y), float(z)));",
    ),
    "smoothstep": (
        _F,
        "T",
        "T low, T high, T x",
        "T t = clamp((x - low) / (high - low), T(0.0), T(1.0));\n    return t * t * (T(3.0) - T(2.0) * t);",
    ),
    "sign": (
        "fi",
        "T",
        "T x",
        "return x > T(0) ? T(1) : (x < T(0) ? T(-1) : T(0));",
    ),
    "roundEven": (_F, "T", "T x", _ROUND_EVEN),
    "rint": (_F, "T", "T x", _ROUND_EVEN),
    "fmin": (
        _F,
        "T",
        "T x, T y",
        "return x != x ? y : (y != y ? x : (y < x ? y : x));",
    ),
    "fmax": (
        _F,
        "T",
        "T x, T y",
        "return x != x ? y : (y != y ? x : (x < y ? y : x));",
    ),
    "isfinite": (_F, "B", "T x", "return !isnan(x) && !isinf(x);"),
    "min3": ("fiu", "T", "T x, T y, T z", "return min(x, min(y, z));"),
    "max3": ("fiu", "T", "T x, T y, T z", "return max(x, max(y, z));"),
    "median3": (
        "fiu",
        "T",
        "T x, T y, T z",
        "return max(min(x, y), min(max(x, y), z));",
    ),
    # ``fmedian3`` is ``fmax(fmin(x, y), fmin(fmax(x, y), z))`` with a NaN too.
    "fmin3": (_F, "T", "T x, T y, T z", _NUMBER.format("min")),
    "fmax3": (_F, "T", "T x, T y, T z", _NUMBER.format("max")),
    "fmedian3": (
        _F,
        "T",
        "T x, T y, T z",
        """
    if (x != x) {
        return y != y ? z : y;
    }
    if (y != y) {
        return x;
    }
    return z != z ? max(x, y) : max(min(x, y), min(max(x, y), z));""",
    ),
    "divide": (_F, "T", "T x, T y", "return x / y;"),
    "signbit": ("f32", "B", "T x", "return (floatBitsToUint(x) >> 31u) != 0u;"),
    "sincos": (_F, "void", "T x, out T s, out T c", "s = sin(x);\n    c = cos(x);"),
    "modf": (
        _F,
        "T",
        "T x, out T whole",
        "T kept = trunc(x);\n    whole = kept;\n    return $SIGNED(x == kept ? T(0.0) : x - kept);",
    ),
    "frexp": (
        "f32",
        "T",
        "T x, out I exponent",
        """
    uint bits = floatBitsToUint(x);
    int shift = 126;
    if ((bits & 0x7F800000u) == 0u) {
        bits = floatBitsToUint(x * 16777216.0);
        shift = 150;
    }
    uint field = (bits >> 23u) & 255u;
    if (field == 0u || field == 255u) {
        exponent = 0;
        return x;
    }
    exponent = int(field) - shift;
    return uintBitsToFloat((bits & 0x807FFFFFu) | 0x3F000000u);""",
    ),
    "isnormal": (
        "f32",
        "B",
        "T x",
        "uint size = floatBitsToUint(x) & 0x7FFFFFFFu;\n    return size >= 0x00800000u && size < 0x7F800000u;",
    ),
    # Every binary16 value is a normal binary32 value or a zero.
    "isnormal.h": (
        "f16",
        "B",
        "T x",
        "uint size = floatBitsToUint(float(x)) & 0x7FFFFFFFu;\n    return size >= 0x38800000u && size < 0x7F800000u;",
    ),
    "modf.h": (
        "f16",
        "T",
        "T x, out T whole",
        """
    float wide = float(x);
    float kept = trunc(wide);
    whole = T(kept);
    uint part = floatBitsToUint(wide == kept ? 0.0 : wide - kept);
    return T(uintBitsToFloat(part | (floatBitsToUint(wide) & 0x80000000u)));""",
    ),
    "frexp.h": (
        "f16",
        "T",
        "T x, out I exponent",
        """
    uint bits = floatBitsToUint(float(x));
    uint field = (bits >> 23u) & 255u;
    if (field == 0u || field == 255u) {
        exponent = 0;
        return x;
    }
    exponent = int(field) - 126;
    return T(uintBitsToFloat((bits & 0x807FFFFFu) | 0x3F000000u));""",
    ),
    "divmodQuotient": ("f32", "T", "T x, T y", "return {p}divmod_pair(x, y).x;"),
    "divmodRemainder": ("f32", "T", "T x, T y", "return {p}divmod_pair(x, y).y;"),
    # Mojo std.math.scalb and POSIX scalb take a floating exponent. Normalize
    # a subnormal base through its exact integer significand times 2^-149 so
    # targets that flush subnormals still compute normal results. A subnormal
    # result needs one round to nearest, ties to even.
    "scalb": (
        "f32",
        "T",
        "T x, T y",
        """
    uint xb = floatBitsToUint(x);
    uint yb = floatBitsToUint(y);
    uint sx = xb & 0x80000000u;
    uint ax = xb & 0x7FFFFFFFu;
    uint ay = yb & 0x7FFFFFFFu;
    if (ax > 0x7F800000u) { return x; }
    if (ay > 0x7F800000u) { return y; }
    if (ay == 0x7F800000u) {
        if (yb == ay) {
            if (ax == 0u) { return uintBitsToFloat(0x7FC00000u); }
            return uintBitsToFloat(sx | 0x7F800000u);
        }
        if (ax == 0x7F800000u) { return uintBitsToFloat(0x7FC00000u); }
        return uintBitsToFloat(sx);
    }
    if (ay != 0u && (ay < 0x3F800000u || trunc(y) != y)) {
        return uintBitsToFloat(0x7FC00000u);
    }
    if (ax == 0u || ax == 0x7F800000u) { return x; }
    int e = int(ax >> 23u);
    if (e == 0) {
        ax = floatBitsToUint(float(ax));
        e = int(ax >> 23u) - 149;
    }
    uint m = (ax & 0x7FFFFFu) | 0x800000u;
    e = e + int(clamp(y, -65000.0, 65000.0));
    if (e >= 255) { return uintBitsToFloat(sx | 0x7F800000u); }
    if (e > 0) {
        return uintBitsToFloat(sx | (uint(e) << 23u) | (m & 0x7FFFFFu));
    }
    if (e < -23) { return uintBitsToFloat(sx); }
    uint k = uint(1 - e);
    uint kept = m >> k;
    uint rest = m & ((1u << k) - 1u);
    uint halfway = 1u << (k - 1u);
    if (rest > halfway || (rest == halfway && (kept & 1u) != 0u)) {
        kept = kept + 1u;
    }
    return uintBitsToFloat(sx | kept);""",
    ),
    "ldexp": (
        "f32",
        "T",
        "T x, I exponent",
        """
    float value = x;
    int left = clamp(exponent, -400, 400);
    for (int step = 0; step < 3; step++) {
        if (left > 127) {
            value = value * 1.7014118346046923e38;
            left = left - 127;
        } else if (left < -126) {
            value = value * 1.9721522630525295e-31;
            left = left + 102;
        }
    }
    return value * uintBitsToFloat(uint(clamp(left, -126, 127) + 127) << 23u);""",
    ),
    "mix.b": ("fiu", "T", "T x, T y, B a", "return a ? y : x;"),
    # The value for ``true`` is the second operand, as in Metal.
    "select": ("fiub", "T", "T x, T y, B a", "return a ? y : x;"),
    "findLSB": (
        "iu",
        "I",
        "T x",
        "return x == T(0) ? -1 : int(bitCount((U(x) & (~U(x) + 1u)) - 1u));",
    ),
    "findMSB": (
        "iu",
        "I",
        "T x",
        """
    uint bits = $FOLDED;
    bits = bits | (bits >> 1u);
    bits = bits | (bits >> 2u);
    bits = bits | (bits >> 4u);
    bits = bits | (bits >> 8u);
    bits = bits | (bits >> 16u);
    return int(bitCount(bits)) - 1;""",
    ),
    "bitfieldReverse": (
        "iu",
        "T",
        "T x",
        """
    uint bits = U(x);
    bits = ((bits >> 1u) & 0x55555555u) | ((bits & 0x55555555u) << 1u);
    bits = ((bits >> 2u) & 0x33333333u) | ((bits & 0x33333333u) << 2u);
    bits = ((bits >> 4u) & 0x0F0F0F0Fu) | ((bits & 0x0F0F0F0Fu) << 4u);
    bits = ((bits >> 8u) & 0x00FF00FFu) | ((bits & 0x00FF00FFu) << 8u);
    return T((bits >> 16u) | (bits << 16u));""",
    ),
    "bitCount.64": (
        "w",
        "I",
        "T x",
        "return int(bitCount(uint(x))) + int(bitCount(uint(uint64_t(x) >> 32u)));",
    ),
    "findLSB.64": (
        "w",
        "I",
        "T x",
        """
    uint64_t bits = uint64_t(x);
    uint64_t below = (bits & (~bits + uint64_t(1))) - uint64_t(1);
    return x == T(0) ? -1 : int(bitCount(uint(below))) + int(bitCount(uint(below >> 32u)));""",
    ),
    "findMSB.64": (
        "w",
        "I",
        "T x",
        """
    uint64_t folded = $FOLDED;
    uint high = uint(folded >> 32u);
    uint bits = high != 0u ? high : uint(folded);
    bits = bits | (bits >> 1u);
    bits = bits | (bits >> 2u);
    bits = bits | (bits >> 4u);
    bits = bits | (bits >> 8u);
    bits = bits | (bits >> 16u);
    return int(bitCount(bits)) + (high != 0u ? 31 : -1);""",
    ),
    "bitfieldReverse.64": (
        "w",
        "T",
        "T x",
        "return T((uint64_t({p}reversed_word(uint(x))) << 32u) | uint64_t({p}reversed_word(uint(uint64_t(x) >> 32u))));",
    ),
    "bitfieldExtract": (
        "iu",
        "T",
        "T value, int offset, int bits",
        """
    if (bits <= 0) {
        return T(0);
    }
    return T(U(value) << uint(32 - offset - bits)) >> uint(32 - bits);""",
    ),
    "bitfieldInsert": (
        "iu",
        "T",
        "T base, T insert, int offset, int bits",
        """
    if (bits <= 0) {
        return base;
    }
    uint mask = (0xFFFFFFFFu >> uint(32 - bits)) << uint(offset);
    return T((U(base) & ~mask) | ((U(insert) << uint(offset)) & mask));""",
    ),
    "bitfieldExtract.64": (
        "w",
        "T",
        "T value, int offset, int bits",
        """
    if (bits <= 0) {
        return T(0);
    }
    return T(uint64_t(value) << uint(64 - offset - bits)) >> uint(64 - bits);""",
    ),
    "bitfieldInsert.64": (
        "w",
        "T",
        "T base, T insert, int offset, int bits",
        """
    if (bits <= 0) {
        return base;
    }
    uint64_t mask = (~uint64_t(0) >> uint(64 - bits)) << uint(offset);
    return T((uint64_t(base) & ~mask) | ((uint64_t(insert) << uint(offset)) & mask));""",
    ),
    "uaddCarry": (
        "u",
        "T",
        "T x, T y, out T carry",
        "uint sum = x + y;\n    carry = sum < x ? 1u : 0u;\n    return sum;",
    ),
    "usubBorrow": (
        "u",
        "T",
        "T x, T y, out T borrow",
        "borrow = x < y ? 1u : 0u;\n    return x - y;",
    ),
    "umulExtended": (
        "u",
        "void",
        "T x, T y, out T high, out T low",
        "high = mulhi(x, y);\n    low = x * y;",
    ),
    "imulExtended": (
        "i",
        "void",
        "T x, T y, out T high, out T low",
        "high = mulhi(x, y);\n    low = int(uint(x) * uint(y));",
    ),
}
for _name, _operator in zip(_RELATIONS.split(), ("<", "<=", ">", ">=", "==", "!=")):
    _COMPONENTS[_name] = ("fiub", "B", "T x, T y", f"return x {_operator} y;")
_COMPONENTS["not"] = ("b", "B", "T x", "return !x;")
# HLSL writes the exponent to a variable of the operand's type.
_COMPONENTS["frexp.f"] = (
    *_COMPONENTS["frexp"][:2],
    "T x, out T exponent",
    _COMPONENTS["frexp"][3]
    .replace("exponent = 0;", "exponent = 0.0;")
    .replace("int(field) - shift", "T(int(field) - shift)"),
)
# The bits of a binary64 value as one 64-bit integer, over its two 32-bit words.
_COMPONENTS["doubleBitsToLong"] = (
    "f64",
    "L",
    "T x",
    "uvec2 words = unpackDouble2x32(x);\n"
    "    return int64_t((uint64_t(words.y) << 32u) | uint64_t(words.x));",
)
_COMPONENTS["longBitsToDouble"] = (
    "i64",
    "D",
    "T x",
    "uint64_t bits = uint64_t(x);\n"
    "    return packDouble2x32(uvec2(uint(bits), uint(bits >> 32u)));",
)
# binary16 values and their bits, through binary32. A NaN stays a NaN, not always with its payload.
_HALF_CAST_TEXTS = {
    "asuint16": ("f16", "S", "T x", "return uint16_t({p}half_bits(float(x)));"),
    "asint16": ("f16", "W", "T x", "return int16_t(uint16_t({p}half_bits(float(x))));"),
    "asfloat16": (
        "n16",
        "H",
        "T x",
        "return float16_t({p}half_value(uint(uint16_t(x))));",
    ),
}
_COMPONENTS.update(_HALF_CAST_TEXTS)
# The same where the target's cast takes one value.
_COMPONENTS["doubleBitsToLong.v"] = ("f64", "L", "T x", "return doubleBitsToLong(x);")
_COMPONENTS["longBitsToDouble.v"] = ("i64", "D", "T x", "return longBitsToDouble(x);")
_COMPONENTS.update(SPECIAL_FUNCTIONS)

# GLSL's two-word forms, for targets with a 64-bit bit cast.
_WORD_PAIR_DEFINITIONS = {
    "unpackDouble2x32": (
        f"""uvec2 {PREFIX}unpackDouble2x32(double x) {{
    uint64_t bits = uint64_t(doubleBitsToLong(x));
    return uvec2(uint(bits), uint(bits >> 32u));
}}"""
    ),
    "packDouble2x32": (
        f"""double {PREFIX}packDouble2x32(uvec2 x) {{
    return longBitsToDouble(int64_t((uint64_t(x.y) << 32u) | uint64_t(x.x)));
}}"""
    ),
}

# binary16 from binary32 and back, on the bits. The first rounds to the nearest value, ties to even.
_HALF_BITS = """uint {p}half_bits(float x) {
    uint bits = floatBitsToUint(x);
    uint sign = (bits >> 16u) & 0x8000u;
    uint size = bits & 0x7FFFFFFFu;
    if (size > 0x7F800000u) {
        return sign | 0x7E00u;
    }
    if (size >= 0x477FF000u) {
        return sign | 0x7C00u;
    }
    if (size < 0x33000000u) {
        return sign;
    }
    uint shift = 13u;
    uint kept = size - 0x38000000u;
    if (size < 0x38800000u) {
        shift = 126u - (size >> 23u);
        kept = (size & 0x007FFFFFu) | 0x00800000u;
    }
    uint rest = kept & ((1u << shift) - 1u);
    uint middle = 1u << (shift - 1u);
    uint value = kept >> shift;
    if (rest > middle || (rest == middle && (value & 1u) != 0u)) {
        value = value + 1u;
    }
    return sign | value;
}"""
_HALF_VALUE = """float {p}half_value(uint bits) {
    uint sign = (bits & 0x8000u) << 16u;
    uint exponent = (bits >> 10u) & 31u;
    uint fraction = bits & 1023u;
    if (exponent == 0u) {
        return uintBitsToFloat(sign | floatBitsToUint(float(fraction) * 5.9604644775390625e-8));
    }
    uint field = exponent == 31u ? 255u : exponent + 112u;
    return uintBitsToFloat(sign | (field << 23u) | (fraction << 13u));
}"""


_SHARED_FUNCTIONS = {
    **CORE_FUNCTIONS,
    **SHARED_BINARY64,
    "half_fma": (
        half_helper_source("cgl_half_fma", 1).replace("cgl_half_fma", "{p}half_fma")
    ),
    # Mojo 1.2 compiles independent SIMD.__divmod__ projections differently.
    # [0] compares x with the rounded product q*y. [1] uses a fused x - q*y.
    # Split each significand into 12-bit pieces to preserve low product bits
    # even on targets that lower fma to separate operations.
    "divmod_pair": (
        """vec2 {p}divmod_pair(float x, float y) {
    uint xb = floatBitsToUint(x);
    uint yb = floatBitsToUint(y);
    uint ax = xb & 0x7FFFFFFFu;
    uint ay = yb & 0x7FFFFFFFu;
    uint sx = xb & 0x80000000u;
    uint sq = (xb ^ yb) & 0x80000000u;
    if (ay == 0u) { return vec2(0.0); }
    bool opposite = (sx != 0u && ax != 0u) != (yb != ay);
    if (ax >= 0x7F800000u || ay >= 0x7F800000u) {
        float invalid = uintBitsToFloat(0x7FC00000u);
        if (ax == 0x7F800000u && ay < 0x7F800000u) {
            return vec2(uintBitsToFloat(sq | 0x7F800000u), invalid);
        }
        if (ay == 0x7F800000u && ax < 0x7F800000u) {
            return vec2(uintBitsToFloat(sq), invalid);
        }
        return vec2(invalid);
    }
    float q = trunc(x / y);
    float qh = uintBitsToFloat(floatBitsToUint(q) & 0xFFFFF000u);
    float yh = uintBitsToFloat(yb & 0xFFFFF000u);
    float ql = q - qh;
    float yl = y - yh;
    float r = (((x - qh * yh) - qh * yl) - ql * yh) - ql * yl;
    if ((floatBitsToUint(q) & 0x7FFFFFFFu) == 0x7F800000u) { r = x - q * y; }
    if (opposite && x != q * y) { q = q - 1.0; }
    if (opposite && r != 0.0) { r = r + y; }
    return vec2(q == 0.0 ? uintBitsToFloat(sq) : q, r == 0.0 ? 0.0 : r);
}"""
    ),
    "half_bits": _HALF_BITS,
    "half_value": _HALF_VALUE,
    "reversed_word": (
        """uint {p}reversed_word(uint x) {
    uint bits = ((x >> 1u) & 0x55555555u) | ((x & 0x55555555u) << 1u);
    bits = ((bits >> 2u) & 0x33333333u) | ((bits & 0x33333333u) << 2u);
    bits = ((bits >> 4u) & 0x0F0F0F0Fu) | ((bits & 0x0F0F0F0Fu) << 4u);
    bits = ((bits >> 8u) & 0x00FF00FFu) | ((bits & 0x00FF00FFu) << 8u);
    return (bits >> 16u) | (bits << 16u);
}"""
    ),
}


def _pack(name):
    """The source of a ``pack`` or ``unpack`` function of the 32-bit word, and of the functions it calls."""
    form, lanes, bits = re.fullmatch(
        r"(?:un)?pack(Half|Snorm|Unorm)([24])x(\d+)", name
    ).groups()
    lanes, bits = int(lanes), int(bits)
    mask = (1 << bits) - 1
    scale = float(mask if form == "Unorm" else mask >> 1)
    fields = []
    for lane in range(lanes):
        shift = lane * bits
        if name.startswith("unpack"):
            field = f"((p >> {shift}u) & {mask}u)"
            top = f"(int(p << {32 - bits - shift}u) >> {32 - bits}u)"
            fields.append(
                {
                    "Half": f"{PREFIX}half_value({field})",
                    "Unorm": f"float({field}) / {scale}",
                    "Snorm": f"max(float({top}) / {scale}, -1.0)",
                }[form]
            )
        else:
            value = f"v.{_LANES[lane]}"
            field = {
                "Half": f"{PREFIX}half_bits({value})",
                "Unorm": f"uint(floor(clamp({value}, 0.0, 1.0) * {scale} + 0.5))",
                "Snorm": (
                    f"(uint(int(floor(clamp({value}, -1.0, 1.0) * {scale} + 0.5))) & {mask}u)"
                ),
            }[form]
            fields.append(f"({field} << {shift}u)" if shift else field)
    definitions = {}
    if form == "Half":
        helper, text = (
            ("half_value", _HALF_VALUE)
            if name.startswith("unpack")
            else ("half_bits", _HALF_BITS)
        )
        definitions[PREFIX + helper] = text.replace("{p}", PREFIX)
    if name.startswith("unpack"):
        text = f"vec{lanes} {PREFIX}{name}(uint p) {{\n    return vec{lanes}({', '.join(fields)});\n}}"
    else:
        text = f"uint {PREFIX}{name}(vec{lanes} v) {{\n    return {' | '.join(fields)};\n}}"
    definitions[PREFIX + name] = text
    return definitions


_PACK_NAMES = _names(_PACKS)


class BuiltinDefinitionError(TranslationDiagnostic):
    """A program that takes the name of a built-in function's helper."""

    code = CODE_PREFIX + "builtin-definition-unsupported"


_SCALAR_SPELLINGS = {
    ("f", 16): "float16_t",
    ("f", 32): "float",
    ("f", 64): "double",
    ("i", 8): "int8_t",
    ("u", 8): "uint8_t",
    ("i", 32): "int",
    ("i", 64): "int64_t",
    ("u", 64): "uint64_t",
    ("u", 16): "uint16_t",
    ("i", 16): "int16_t",
    ("u", 32): "uint",
    ("b", 1): "bool",
}
_VECTOR_SPELLINGS = {
    ("f", 16): "f16vec",
    ("f", 32): "vec",
    ("f", 64): "dvec",
    ("i", 8): "i8vec",
    ("u", 8): "u8vec",
    ("i", 32): "ivec",
    ("i", 64): "i64vec",
    ("u", 64): "u64vec",
    ("u", 16): "u16vec",
    ("i", 16): "i16vec",
    ("u", 32): "uvec",
    ("b", 1): "bvec",
}


def value_spelling(value):
    key = (value.kind, value.bits)
    if value.lanes == 1:
        return _SCALAR_SPELLINGS[key]
    return f"{_VECTOR_SPELLINGS[key]}{value.lanes}"


def _parameters(text):
    """(is out, type letter, name) of each parameter of a component definition."""
    parameters = []
    for part in text.split(", "):
        *qualifier, letter, name = part.split()
        parameters.append((bool(qualifier), letter, name))
    return parameters


def _letter_type(letter, value, lanes=1):
    if letter == "int":
        return INT32
    return {
        "T": value.scalar,
        "I": INT32,
        "U": UINT32,
        "B": BOOL,
        "L": HubType("i", 64),
        "D": HubType("f", 64),
        "H": HubType("f", 16),
        "S": HubType("u", 16),
        "W": HubType("i", 16),
    }[letter].with_lanes(lanes)


def _core_definitions(text):
    """The sources of the shared functions ``text`` calls, each after the ones it calls."""
    definitions = {}
    for name in re.findall(r"\{p\}(\w+)\(", text):
        if name in _SHARED_FUNCTIONS and PREFIX + name not in definitions:
            source = _SHARED_FUNCTIONS[name]
            header, _, body = source.partition("{\n")
            definitions.update(_core_definitions(body))
            definitions[PREFIX + name] = source.replace("{p}", PREFIX)
    return definitions


def _component_definitions(name, value, source=None):
    """The sources of the helper of ``name`` for one component of ``value``, and for all of them."""
    _kinds, result, parameters, body = _COMPONENTS[name]
    prefix = _WRITING_PREFIX if "out " in parameters else PREFIX
    helper = f"{prefix}{name.replace('.', '_')}_{value.kind}{value.bits}"
    scalar = value_spelling(value.scalar)
    if name == "j1.d":
        # HIP's OCML applies the sign only for x < 0. CUDA preserves negative zero.
        body = body.replace("$J1_ZERO", "0.0" if source == "hip" else "x")
    if name.startswith("findMSB"):
        folded = "x"
        if value.kind == "i":
            word = "uint64_t" if value.bits == 64 else "uint"
            zero = "int64_t(0)" if value.bits == 64 else "0"
            folded = f"{word}(x < {zero} ? ~x : x)"
        body = body.replace("$FOLDED", folded)
    if "$ROUND_UP" in body:
        # Only a floor of -1 can round up to zero. Adding one loses its sign.
        # Binary32 restores it below. Neither half nor double needs integer casts.
        increment = "whole + T(1.0)"
        if value.scalar != FLOAT32:
            increment = f"whole == T(-1.0) ? -T(0.0) : {increment}"
        body = body.replace("$ROUND_UP", increment)
    # A zero result keeps the sign of ``x``, from the bits, which no compiler folds as it does ``x * 0.0``.
    body = re.sub(
        r"\$SIGNED\((.*)\);",
        (
            r"uintBitsToFloat(floatBitsToUint(\1) | (floatBitsToUint(x) & 0x80000000u));"
            if value.scalar == FLOAT32
            else r"\1;"
        ),
        body,
    )
    parameters = _parameters(parameters)

    def spelled(letter, lanes):
        if letter == "void":
            return "void"
        return value_spelling(_letter_type(letter, value, lanes))

    def signature(function, lanes):
        listed = ", ".join(
            f"{'out ' if is_out else ''}{spelled(letter, lanes)} {parameter}"
            for is_out, letter, parameter in parameters
        )
        return f"{spelled(result, lanes)} {function}({listed})"

    body = re.sub(
        r"\b[TIU](?=[ (])",
        lambda match: {"T": scalar, "I": "int", "U": "uint"}[match[0]],
        body.strip("\n"),
    )
    if not body.startswith("    "):
        body = "    " + body
    definitions = _core_definitions(body)
    definitions[helper] = f"{signature(helper, 1)} {{\n{body}\n}}".replace(
        "{p}", PREFIX
    )
    if value.lanes == 1:
        return helper, definitions
    lift = f"{helper}_v{value.lanes}"
    lines, results = [], []
    outputs = [
        (letter, parameter) for is_out, letter, parameter in parameters if is_out
    ]
    for lane in _LANES[: value.lanes]:
        operands = [
            (
                parameter
                if letter == "int"
                else f"{parameter}_{lane}" if is_out else f"{parameter}.{lane}"
            )
            for is_out, letter, parameter in parameters
        ]
        for letter, parameter in outputs:
            lines.append(f"{spelled(letter, 1)} {parameter}_{lane};")
        applied = f"{helper}({', '.join(operands)})"
        if result == "void":
            lines.append(f"{applied};")
        elif outputs:
            lines.append(f"{spelled(result, 1)} result_{lane} = {applied};")
            results.append(f"result_{lane}")
        else:
            results.append(applied)
    for letter, parameter in outputs:
        values = ", ".join(f"{parameter}_{lane}" for lane in _LANES[: value.lanes])
        lines.append(f"{parameter} = {spelled(letter, value.lanes)}({values});")
    if results:
        lines.append(f"return {spelled(result, value.lanes)}({', '.join(results)});")
    body = "\n".join(f"    {line}" for line in lines)
    definitions[lift] = f"{signature(lift, value.lanes)} {{\n{body}\n}}"
    return lift, definitions


# Function -> its number of operands.
_GEOMETRIC = {
    "distance": 2,
    "faceforward": 3,
    "distance_squared": 2,
    "length_squared": 1,
}


def _geometric(name, value):
    """``distance``, ``faceforward`` and MSL's squared lengths, which take whole vectors."""
    helper = f"{PREFIX}{name}_{value.kind}{value.bits}_v{value.lanes}"
    vector, scalar = value_spelling(value), value_spelling(value.scalar)
    if name.endswith("_squared"):
        two = name == "distance_squared"
        parameters = f"{vector} a, {vector} b" if two else f"{vector} a"
        product = "d * d" if value.lanes == 1 else "dot(d, d)"
        text = (
            f"{scalar} {helper}({parameters}) {{\n"
            f"    {vector} d = {'a - b' if two else 'a'};\n    return {product};\n}}"
        )
        return helper, {helper: text}
    if name == "distance":
        text = f"{scalar} {helper}({vector} a, {vector} b) {{\n    return length(a - b);\n}}"
        return helper, {helper: text}
    product = "reference * i" if value.lanes == 1 else "dot(reference, i)"
    text = (
        f"{vector} {helper}({vector} n, {vector} i, {vector} reference) {{\n"
        f"    return {product} < {scalar}(0.0) ? n : -n;\n}}"
    )
    return helper, {helper: text}


def _outer_product(column, row):
    helper = f"{PREFIX}outerProduct_{column.lanes}{row.lanes}"
    # CrossGL's matCxR has C columns of R rows; the columns are ``column`` times each lane of ``row``.
    shape = (
        f"mat{row.lanes}x{column.lanes}"
        if row.lanes != column.lanes
        else f"mat{row.lanes}"
    )
    columns = ", ".join(f"c * r.{lane}" for lane in _LANES[: row.lanes])
    return helper, {
        helper: (
            f"{shape} {helper}({value_spelling(column)} c, {value_spelling(row)} r) {{\n"
            f"    return {shape}({columns});\n}}"
        )
    }


@functools.lru_cache(maxsize=None)
def parsed_function(text):
    """The function the CrossGL source ``text`` defines; copy it before adding it to a program."""
    from ..source_registry import SOURCE_REGISTRY, register_default_sources

    register_default_sources()
    program = SOURCE_REGISTRY.get("cgl").parse(
        "shader __cgl_rule_helpers {\n" + text + "\n}\n"
    )
    (function,) = program.functions
    return function


def _takes(kinds, value):
    if kinds == "n16":
        return value.kind in "iu" and value.bits == 16
    if kinds == "w":
        return value.kind in "iu" and value.bits == 64
    if kinds[1:].isdigit():
        return value.scalar == HubType(kinds[0], int(kinds[1:]))
    if value.kind not in kinds:
        return False
    return value.kind == "f" or value.bits in (1, 32)


_COMPONENTS.update(DOUBLE_COMPONENTS)
_COMPONENTS.update(SPECIAL_BINARY64)
_DOUBLE = HubType("f", 64)
_HALF = HubType("f", 16)


class _Calls(ScopedWalker):
    """Rewrites the calls in place and records the helpers they need, each after the ones it calls."""

    infers_locals = True

    def __init__(self, program, target, user_names, source):
        super().__init__(program)
        self.source = source
        self.missing = MISSING[target]
        self.signed_modf = target == "opengl"
        self.doubles_only = target == SOFTWARE_DOUBLES
        if target == "directx" and source in ("directx", "hlsl"):
            # The program's own ``frac(d)`` computes in ``float``.
            self.missing = self.missing - HLSL_DOUBLES
        self.keeps_order = target in PRECISE_TARGETS
        self.user_names = user_names
        self.definitions = {}

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode):
            return
        name = call_name(node)
        if name in self.user_names:
            return
        forms = {
            name,
            *(f"{name}.{form}" for form in ("v", "b", "d", "64", "n", "u", "h")),
        }
        if not forms & self.missing:
            return
        arguments = list(node.arguments or [])
        types = [self.scope.infer(argument) for argument in arguments]
        if not types or any(value is None for value in types):
            return
        if self.doubles_only and all(value.scalar != _DOUBLE for value in types):
            return
        if (
            self.source == "cgl"
            and name in {"bitfieldExtract", "bitfieldInsert"}
            and any(value.kind not in {"i", "u"} for value in types)
        ):
            # This pass can run before the CrossGL argument check. A helper
            # cast such as int(1.5) would hide an invalid offset from it.
            return
        # Some GLSL drivers lower modf to x - trunc(x), losing the sign
        # at negative integers. The signed helper covers binary32 only.
        if (
            self.signed_modf
            and name == "modf"
            and (len(types) != 2 or types[0].scalar != FLOAT32 or types[0] != types[1])
        ):
            return
        if name == "isnormal":
            if is_pure(arguments[0]):
                return  # :mod:`.float_relations` writes the test in place.
            name = "isnormal.h" if types[0].scalar == _HALF else name
        if name == "mix":
            name = "mix.b" if types[-1].kind == "b" else name
        if name == "frexp" and types[-1].kind == "f":
            name = "frexp.f"
        if name == "select" and types[-1].kind != "b":
            return
        double = f"{name}.d"
        if any(value.scalar == _DOUBLE for value in types):
            if double in DOUBLE_GEOMETRY and double in self.missing:
                self._write_double_geometry(node, double, arguments, types)
                return
            if double in _COMPONENTS and {name, double} & self.missing:
                self._write_components(node, double, arguments, types)
                return
        if f"{name}.v" in _COMPONENTS and f"{name}.v" in self.missing:
            name = f"{name}.v" if types[0].lanes > 1 else name
        if types[0].kind == "u" and f"{name}.u" in self.missing:
            # The absolute value of an unsigned integer, which most languages do not declare.
            if len(types) == 1:
                value = call(value_spelling(types[0]), arguments)
                value.annotations["cgl_rule_type"] = types[0]
                replace_call(node, value)
            return
        if types[0].bits in (8, 16) and f"{name}.n" in self.missing:
            self._write_wider(node, arguments, types)
            return
        if f"{name}.64" in self.missing and types[0].bits == 64:
            name = f"{name}.64"
        if f"{name}.h" in self.missing and types[0].scalar == _HALF:
            name = f"{name}.h"
        if name not in (*self.missing, "isnormal.h") and not (
            f"{name}.v" in self.missing and any(value.lanes > 1 for value in types)
        ):
            return
        if name == "fabs":
            # C's name of the floating-point absolute value, which these targets have under CrossGL's.
            if len(types) == 1 and types[0].kind == "f":
                node.function = A.IdentifierNode("abs")
        elif name in _PACK_NAMES:
            self._write_pack(node, name, arguments, types)
        elif name in WIDE_BIT_CASTS or name in DOUBLE_WORDS:
            cast = WIDE_BIT_CASTS.get(name) or DOUBLE_WORDS[name]
            operand, result, _spelling, parameter, _body = cast
            if len(types) == 1 and types[0].lanes == operand.lanes:
                if types != [operand]:
                    # ``doubleBitsToInt64(2.5)`` takes the operand as a double.
                    arguments = [call(parameter.split()[0], arguments)]
                self._write(node, self._wide_bit_cast(name), arguments, result)
        elif name in METAL_PACKS:
            self._write_metal_pack(node, name, arguments, types)
        elif name in _WORD_PAIR_DEFINITIONS:
            pair, double = UINT32.with_lanes(2), HubType("f", 64)
            operand, result = (pair, double) if name[0] == "p" else (double, pair)
            if types == [operand]:
                definition = {PREFIX + name: _WORD_PAIR_DEFINITIONS[name]}
                self._write(node, (PREFIX + name, definition), arguments, result)
        elif name in _GEOMETRIC:
            self._write_geometric(node, name, arguments, types)
        elif name == "outerProduct":
            if len(types) == 2 and all(
                value.scalar == HubType("f", 32) and value.lanes > 1 for value in types
            ):
                self._write(node, _outer_product(*types), arguments, None)
        else:
            self._write_components(node, name, arguments, types)

    def _write(self, node, helper, arguments, result):
        function, definitions = helper
        for defined, text in definitions.items():
            self.definitions.setdefault(defined, text)
        replacement = call(function, arguments)
        if result is not None:
            replacement.annotations["cgl_rule_type"] = result
        replace_call(node, replacement)

    def _write_wider(self, node, arguments, types):
        """The function of 32-bit integers for operands of 8 or 16 bits, and its result in their type."""
        narrow = types[0]
        if narrow.kind not in "iu":
            return
        wide = HubType(narrow.kind, 32, narrow.lanes)
        operands = []
        for argument, value in zip(arguments, types):
            if value == narrow:
                argument = call(value_spelling(wide), [argument])
                argument.annotations["cgl_rule_type"] = wide
            operands.append(argument)
        inner = call(call_name(node), operands)
        inner.annotations["cgl_rule_type"] = wide
        self.visit(inner)
        outer = call(value_spelling(narrow), [inner])
        outer.annotations["cgl_rule_type"] = narrow
        replace_call(node, outer)

    def _wide_bit_cast(self, name):
        """The helper of a function of :mod:`.wide_bit_casts` and the texts of those it calls."""
        texts, pending = {}, [name]
        while pending:
            name = pending.pop()
            table = WIDE_BIT_CASTS if name in WIDE_BIT_CASTS else DOUBLE_WORDS
            _operand, _result, spelling, parameter, body = table[name]
            for called in DOUBLE_WORDS:
                if called in self.missing and re.search(rf"\b{called}\b", body):
                    body = re.sub(rf"\b{called}\b", PREFIX + called, body)
                    pending.append(called)
            texts[PREFIX + name] = (
                f"{spelling} {PREFIX}{name}({parameter}) {{\n    {body}\n}}"
            )
        root = next(iter(texts))
        return root, dict(reversed(list(texts.items())))

    def _write_pack(self, node, name, arguments, types):
        lanes = int(re.search(r"([24])x", name).group(1))
        vector = HubType("f", 32, lanes)
        operand, result = (
            (UINT32, vector) if name.startswith("unpack") else (vector, UINT32)
        )
        if types == [operand]:
            self._write(node, (PREFIX + name, _pack(name)), arguments, result)

    def _write_metal_pack(self, node, name, arguments, types):
        packs, scalar, _form, _layout = METAL_PACKS[name]
        helper, sources, lanes = metal_pack_definition(name)
        vector = HubType("f", 16 if scalar == "half" else 32, lanes)
        if types != [vector if packs else UINT32]:
            return
        wide = vector.scalar == HubType("f", 32)
        if packs and not wide:
            arguments = [call(f"vec{lanes}", arguments)]
        self._write(
            node, (helper, sources), arguments, UINT32 if packs or not wide else vector
        )
        if not packs and not wide:
            inner = clone(node)
            inner.annotations["cgl_rule_type"] = HubType("f", 32, lanes)
            outer = call(f"f16vec{lanes}", [inner])
            outer.annotations["cgl_rule_type"] = vector
            replace_call(node, outer)

    def _write_geometric(self, node, name, arguments, types):
        value = types[0]
        if (
            len(types) != _GEOMETRIC[name]
            or len(set(types)) != 1
            or not _takes("f", value)
        ):
            return
        result = value if name == "faceforward" else value.scalar
        self._write(node, _geometric(name, value), arguments, result)

    def _write_double_geometry(self, node, name, arguments, types):
        """A vector function in ``double``, with operands of other types converted."""
        lanes = max(value.lanes for value in types)
        parameters, result, _body = DOUBLE_GEOMETRY[name]
        parameters = parameters.split(", ")
        if len(parameters) != len(arguments) or (name == "cross.d" and lanes != 3):
            return
        operands = []
        for parameter, argument, value in zip(parameters, arguments, types):
            wanted = _DOUBLE.with_lanes(lanes if parameter[0] == "V" else 1)
            if value.lanes != wanted.lanes or value.kind not in "fiu":
                return
            if value != wanted:
                argument = call(value_spelling(wanted), [argument])
                argument.annotations["cgl_rule_type"] = wanted
            operands.append(argument)
        helper, text = double_geometry(name, lanes, PREFIX)
        value = _DOUBLE.with_lanes(lanes if result == "V" else 1)
        self._write(node, (helper, {helper: text}), operands, value)

    def _write_components(self, node, name, arguments, types):
        kinds, result, parameters, _body = _COMPONENTS[name]
        parameters = _parameters(parameters)
        if len(parameters) != len(arguments):
            return
        values = [
            value
            for (_out, letter, _name), value in zip(parameters, types)
            if letter == "T"
        ]
        common = values[0]
        for value in values[1:]:
            if value != common:
                common = arithmetic_result(common, value)
        if common.kind in "iu" and "f" == kinds[0] and kinds in ("f", "f32"):
            common = HubType("f", 32, common.lanes)
        lanes = max(
            value.lanes
            for (_out, letter, _name), value in zip(parameters, types)
            if letter != "int"
        )
        common = common.with_lanes(lanes)
        if name == "signbit" and common.scalar == _HALF:
            common = HubType("f", 32, lanes)
        narrow = None
        if name in SPECIAL_FUNCTIONS and common.scalar == HubType("f", 16):
            # binary32 holds the operands, and the result rounds once more.
            narrow, common = common, HubType("f", 32, lanes)
        if not _takes(kinds, common) or lanes not in (1, 2, 3, 4):
            return
        operands = []
        for (is_out, letter, _name), argument, value in zip(
            parameters, arguments, types
        ):
            wanted = _letter_type(letter, common, lanes)
            if value != wanted:
                if is_out or value.lanes not in (1, wanted.lanes):
                    return
                argument = call(value_spelling(wanted), [argument])
                argument.annotations["cgl_rule_type"] = wanted
            operands.append(argument)
        helper, definitions = _component_definitions(name, common, self.source)
        if self.keeps_order and (
            name in SPECIAL_FUNCTIONS
            or name in SPECIAL_BINARY64
            or name in {"divmodQuotient", "divmodRemainder"}
        ):
            definitions = {
                defined: f"@precise\n{text}" for defined, text in definitions.items()
            }
        self._write(
            node,
            (helper, definitions),
            operands,
            None if result == "void" else _letter_type(result, common, lanes),
        )
        if narrow is not None:
            wide = call(call_name(node), node.arguments)
            wide.annotations.update(node.annotations)
            replacement = call(value_spelling(narrow), [wide])
            replacement.annotations["cgl_rule_type"] = narrow
            replace_call(node, replacement)


def define_builtin_functions(program, target, source=None) -> int:
    """Rewrite the calls of the functions ``target`` lacks; returns the number of helpers added."""
    target = str(target or "").lower()
    if target not in MISSING:
        return 0
    functions = list(iter_functions(program))
    names = {getattr(function, "name", None) or "" for function in functions}
    walker = _Calls(program, target, names, source)
    walker.run_program()
    if not walker.definitions:
        return 0
    taken = {
        getattr(function, "name", None)
        for function in functions
        if not is_helper(function)
    }
    for name in walker.definitions:
        if name in taken:
            raise BuiltinDefinitionError(
                f"the program defines {name}, a name reserved for the built-in function helpers",
                target=target,
            )
    program_functions = getattr(program, "functions", None)
    if not isinstance(program_functions, list):
        raise BuiltinDefinitionError(
            f"the program has no function list to receive the built-in function helpers for {target}",
            target=target,
        )
    added = []
    for name, text in walker.definitions.items():
        if name not in names:
            function = clone(parsed_function(text))
            function.annotations[HELPER_MARK] = _MARK
            computed = _DOUBLE if "double" in text else HubType("f", 32)
            for node in iter_subtree_nodes(function):
                if call_name(node) in LIBM_INTRINSICS:
                    # Helpers are not annotated again, and these compute in one type only.
                    node.annotations["cgl_rule_type"] = computed
            added.append(function)
    program_functions[0:0] = added
    return len(added)
