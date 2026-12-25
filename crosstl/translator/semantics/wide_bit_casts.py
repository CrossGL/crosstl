"""GLSL's functions between 64-bit integers, doubles and pairs of 32-bit integers.

``packUint2x32``, ``doubleBitsToInt64`` and the like come with GL_EXT_shader_explicit_arithmetic_types_int64 (and
GL_ARB_gpu_shader_int64 before it). No other language has functions of these names, so
:mod:`.builtin_definitions` declares them there from shifts and GLSL 4.60's ``packDouble2x32``.
"""

from __future__ import annotations

from .hub_types import HubType

__all__ = ["WIDE_BIT_CASTS"]

_PAIR = HubType("u", 32, 2)
_SIGNED_PAIR = HubType("i", 32, 2)
_DOUBLE = HubType("f", 64)
_LONG = HubType("i", 64)
_ULONG = HubType("u", 64)

_JOIN = "(uint64_t({0}.y) << 32) | uint64_t({0}.x)"
_SPLIT = "uvec2(uint({0} & 4294967295ul), uint({0} >> 32))"

# Name -> (the operand's type, the result's type, the result's spelling, the parameter, the body).
WIDE_BIT_CASTS = {
    "packUint2x32": (
        _PAIR,
        _ULONG,
        "uint64_t",
        "uvec2 v",
        f"return {_JOIN.format('v')};",
    ),
    "packInt2x32": (
        _SIGNED_PAIR,
        _LONG,
        "int64_t",
        "ivec2 v",
        f"uvec2 w = uvec2(v);\n    return int64_t({_JOIN.format('w')});",
    ),
    "unpackUint2x32": (
        _ULONG,
        _PAIR,
        "uvec2",
        "uint64_t v",
        f"return {_SPLIT.format('v')};",
    ),
    "unpackInt2x32": (
        _LONG,
        _SIGNED_PAIR,
        "ivec2",
        "int64_t v",
        f"uint64_t w = uint64_t(v);\n    return ivec2({_SPLIT.format('w')});",
    ),
    "doubleBitsToUint64": (
        _DOUBLE,
        _ULONG,
        "uint64_t",
        "double v",
        f"uvec2 w = unpackDouble2x32(v);\n    return {_JOIN.format('w')};",
    ),
    "doubleBitsToInt64": (
        _DOUBLE,
        _LONG,
        "int64_t",
        "double v",
        f"uvec2 w = unpackDouble2x32(v);\n    return int64_t({_JOIN.format('w')});",
    ),
    "uint64BitsToDouble": (
        _ULONG,
        _DOUBLE,
        "double",
        "uint64_t v",
        f"return packDouble2x32({_SPLIT.format('v')});",
    ),
    "int64BitsToDouble": (
        _LONG,
        _DOUBLE,
        "double",
        "int64_t v",
        f"uint64_t w = uint64_t(v);\n    return packDouble2x32({_SPLIT.format('w')});",
    ),
}
