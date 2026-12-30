"""The functions of ``cuda_fp16.h`` that no CrossGL expression stands for, as CUDA source.

CrossGL computes on half values as CUDA's operators do. These functions do more: they round in a given direction,
saturate the result to [0, 1], compare pairs, or convert to an integer (NVIDIA CUDA Math API, "Half Precision
Intrinsics" and "Bfloat16 Precision Intrinsics"). :func:`half_definition` gives the definition that the host code of
``cuda_fp16.hpp`` has, and the one of the PTX instruction for a function that only a device runs:

- ``cvt.rm`` and the other directed conversions round the nearest value one step on when it is on the wrong side;
- ``cvt.rni.s16.f16`` clamps to the integer type and turns NaN into 0;
- ``add.sat`` and ``fma.rn.sat`` clamp to [0, 1] and turn NaN into 0, and ``fma.rn.relu`` keeps NaN.

``cuda_bf16.h`` declares the same functions for ``__nv_bfloat16``.
"""

from __future__ import annotations

__all__ = ["half_definition"]

_HEAD = "static __device__ {result} {name}({parameters}) {{ {body} }}\n"
_COMPARISONS = {
    "eq": "{a} == {b}",
    "ne": "({a} < {b} || {a} > {b})",
    "ge": "{a} >= {b}",
    "gt": "{a} > {b}",
    "le": "{a} <= {b}",
    "lt": "{a} < {b}",
    "equ": "!({a} < {b} || {a} > {b})",
    "neu": "!({a} == {b})",
    "geu": "!({a} < {b})",
    "gtu": "!({a} <= {b})",
    "leu": "!({a} > {b})",
    "ltu": "!({a} >= {b})",
}
_SATURATED = "return r > ({T})0.0f ? (r < ({T})1.0f ? r : ({T})1.0f) : ({T})0.0f;"
# Name -> result, parameters and body. ``{T}`` is the value type and ``{T2}`` its pair.
_FUNCTIONS = {
    "__hadd_sat": ("{T}", "{T} a, {T} b", "{T} r = a + b; " + _SATURATED),
    "__hsub_sat": ("{T}", "{T} a, {T} b", "{T} r = a - b; " + _SATURATED),
    "__hmul_sat": ("{T}", "{T} a, {T} b", "{T} r = a * b; " + _SATURATED),
    "__hfma_sat": (
        "{T}",
        "{T} a, {T} b, {T} c",
        "{T} r = __hfma(a, b, c); " + _SATURATED,
    ),
    "__hfma_relu": (
        "{T}",
        "{T} a, {T} b, {T} c",
        "{T} r = __hfma(a, b, c); return r < ({T})0.0f ? ({T})0.0f : r;",
    ),
    "htanh_approx": ("{T}", "{T} a", "return htanh(a);"),
    "__hcmadd": (
        "{T2}",
        "{T2} a, {T2} b, {T2} c",
        "{T2} r; r.x = __hfma(-a.y, b.y, __hfma(a.x, b.x, c.x)); r.y = __hfma(a.y, b.x, __hfma(a.x, b.y, c.y)); "
        "return r;",
    ),
    "__hisnan2": (
        "{T2}",
        "{T2} a",
        "{T2} r; r.x = ({T})(__hisnan(a.x) ? 1.0f : 0.0f); r.y = ({T})(__hisnan(a.y) ? 1.0f : 0.0f); return r;",
    ),
    "__double2half": ("{T}", "double a", "return ({T})cgl_float_of_double(a);"),
    "__double2half_rn": ("{T}", "double a", "return ({T})cgl_float_of_double(a);"),
    "__half_as_ushort": ("unsigned short", "{T} a", "return float16BitsToUint16(a);"),
    "__half_as_short": ("short", "{T} a", "return (short)float16BitsToUint16(a);"),
    "__ushort_as_half": ("{T}", "unsigned short a", "return uint16BitsToFloat16(a);"),
    "__short_as_half": (
        "{T}",
        "short a",
        "return uint16BitsToFloat16((unsigned short)a);",
    ),
    "__float2half_rz": (
        "{T}",
        "float a",
        "{T} r = ({T})a; if (!(fabsf((float)r) > fabsf(a))) return r; "
        "return __ushort_as_half((unsigned short)((unsigned int)__half_as_ushort(r) - 1u));",
    ),
    "__float2half_rd": (
        "{T}",
        "float a",
        "{T} r = ({T})a; if (!((float)r > a)) return r; unsigned int bits = (unsigned int)__half_as_ushort(r); "
        "return __ushort_as_half((unsigned short)(bits == 0u ? 0x8001u : bits >= 0x8000u ? bits + 1u : bits - 1u));",
    ),
    "__float2half_ru": (
        "{T}",
        "float a",
        "{T} r = ({T})a; if (!((float)r < a)) return r; unsigned int bits = (unsigned int)__half_as_ushort(r); "
        "return __ushort_as_half((unsigned short)(bits == 0x8000u ? 1u : bits > 0x8000u ? bits - 1u : bits + 1u));",
    ),
}
# A binary64 value goes through binary32 without a second rounding: an inexact one takes the neighbour with an odd last
# bit, which no 16-bit value and no midpoint of two has.
_ODD = (
    "float n = (float)a; unsigned int bits = __float_as_uint(n); "
    "if ((double)n != a && (bits & 1u) == 0u && (bits & 0x7fffffffu) <= 0x7f800000u) "
    "bits = fabs((double)n) < fabs(a) ? bits + 1u : bits - 1u; return __uint_as_float(bits);"
)
_FUNCTIONS["cgl_float_of_double"] = ("float", "double a", _ODD)
_AWAY = {"rz": "false", "rd": "a < 0.0f", "ru": "a > 0.0f"}
for _mode, _away in _AWAY.items():
    # A bfloat16 value is the upper half of a binary32 value.
    _FUNCTIONS[f"__float2bfloat16_{_mode}"] = (
        "__nv_bfloat16",
        "float a",
        "if (isnan(a)) return (__nv_bfloat16)a; unsigned int bits = __float_as_uint(a); "
        f"unsigned int kept = bits & 0xffff0000u; if (kept != bits && {_away}) kept += 0x10000u; "
        "return (__nv_bfloat16)__uint_as_float(kept);",
    )
    for _type in ("half", "bfloat16"):
        _FUNCTIONS[f"__double2{_type}_{_mode}"] = (
            "__half" if _type == "half" else "__nv_bfloat16",
            "double a",
            f"return __float2{_type}_{_mode}(cgl_float_of_double(a));",
        )
        if _type == "bfloat16":
            for _short in ("short", "unsigned short"):
                _FUNCTIONS[f"__{_short.replace('nsigned ', '')}2bfloat16_{_mode}"] = (
                    "__nv_bfloat16",
                    f"{_short} a",
                    f"return __float2bfloat16_{_mode}((float)a);",
                )

# The functions that work on each half of a pair as the function named here does on one value, and its operand count.
_PAIRS = {
    "__hadd2_sat": ("__hadd_sat", 2),
    "__hsub2_sat": ("__hsub_sat", 2),
    "__hmul2_sat": ("__hmul_sat", 2),
    "__hfma2_sat": ("__hfma_sat", 3),
    "__hfma2_relu": ("__hfma_relu", 3),
    "__hmax2_nan": ("__hmax_nan", 2),
    "__hmin2_nan": ("__hmin_nan", 2),
    "h2tanh_approx": ("htanh", 1),
}
# The integer types with their least and greatest values. The finite half values that are beyond a type are only those
# beyond a 16-bit one, so a wider conversion clamps the infinities alone.
_INTEGERS = {
    "short": ("short", "int", "-32768", "32767"),
    "ushort": ("unsigned short", "uint", "0", "65535"),
    "char": ("signed char", "int", "-128", "127"),
    "uchar": ("unsigned char", "uint", "0", "255"),
    "int": ("int", "int", "(-2147483647 - 1)", "2147483647"),
    "uint": ("unsigned int", "uint", "0", "4294967295u"),
    "ll": (
        "long long",
        "ll",
        "(-9223372036854775807ll - 1ll)",
        "9223372036854775807ll",
    ),
    "ull": ("unsigned long long", "ull", "0", "18446744073709551615ull"),
}
_MODES = ("rn", "rz", "rd", "ru")


def _paired(name):
    single, count = _PAIRS[name]
    names = "abc"[:count]
    body = " ".join(
        f"r.{lane} = {single}({', '.join(f'{item}.{lane}' for item in names)});"
        for lane in "xy"
    )
    return "{T2}", ", ".join(f"{{T2}} {item}" for item in names), f"{{T2}} r; {body} return r;"  # fmt: skip


def _compared(name):
    """A comparison of two pairs: ``__heq2`` gives 1.0 or 0.0, ``__heq2_mask`` bits and ``__hbeq2`` one truth value."""
    both = name.startswith("__hb")
    relation = name.removeprefix("__hb" if both else "__h").removesuffix("_mask")
    relation = relation.removesuffix("2")
    if relation not in _COMPARISONS or not name.removesuffix("_mask").endswith("2"):
        return None
    x, y = (_COMPARISONS[relation].format(a=f"a.{lane}", b=f"b.{lane}") for lane in "xy")  # fmt: skip
    if both:
        return "bool", "{T2} a, {T2} b", f"return ({x}) && ({y});"
    if name.endswith("_mask"):
        return (
            "unsigned int",
            "{T2} a, {T2} b",
            f"return (({x}) ? 0xffffu : 0u) | (({y}) ? 0xffff0000u : 0u);",
        )
    return (
        "{T2}",
        "{T2} a, {T2} b",
        f"{{T2}} r; r.x = ({{T}})(({x}) ? 1.0f : 0.0f); r.y = ({{T}})(({y}) ? 1.0f : 0.0f); return r;",
    )


def _converted(name):
    """``__half2short_rn`` and ``__int2half_rz``."""
    base, _, mode = name.removeprefix("__").rpartition("_")
    if mode not in _MODES:
        return None
    if base.startswith("half2") and base[5:] in _INTEGERS:
        spelled, wide, low, high = _INTEGERS[base[5:]]
        narrow = base[5:] in ("short", "ushort", "char", "uchar")
        largest = f"{high}.0f" if narrow else "65504.0f"
        least = "0.0f" if low == "0" else f"{low}.0f" if narrow else "-65504.0f"
        return (
            spelled,
            "{T} a",
            (
                f"float f = (float)a; if (isnan(f)) return ({spelled})0; "
                f"if (f > {largest}) return ({spelled}){high}; if (f < {least}) return ({spelled}){low}; "
                f"return ({spelled})__float2{wide}_{mode}(f);"
            ),
        )
    if base.endswith("2half") and base[:-5] in _INTEGERS:
        # An integer that binary32 does not hold is beyond every half value, so the first rounding changes nothing.
        spelled = _INTEGERS[base[:-5]][0]
        return "{T}", f"{spelled} a", (
            "return ({T})(float)a;" if mode == "rn" else f"return __float2half_{mode}((float)a);"
        )  # fmt: skip
    return None


def half_definition(name, bfloat):
    """The CUDA source of the function ``name``, on bfloat16 values with ``bfloat``, or ``None``."""
    if name in _FUNCTIONS:
        parts = _FUNCTIONS[name]
    elif name in _PAIRS:
        parts = _paired(name)
    else:
        parts = _compared(name) or _converted(name)
    if parts is None:
        return None
    value = "__nv_bfloat16" if bfloat else "__half"
    result, parameters, body = (
        part.replace("{T2}", value + "2").replace("{T}", value) for part in parts
    )
    return _HEAD.format(result=result, name=name, parameters=parameters, body=body)
