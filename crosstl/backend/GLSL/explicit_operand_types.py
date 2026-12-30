"""Types of GLSL operations and built-in calls on numbers of explicit width.

GL_EXT_shader_explicit_arithmetic_types computes ``int16_t`` and ``float16_t`` at their own width. Operands of two types
meet at the one that loses least: a floating-point type before an integer, then the wider type, then the unsigned one.
``i16 + 1`` is an ``int``, ``i16 + 1s`` an ``int16_t`` and ``i16 * f16`` a ``float16_t``. The extension has no overloads
of ``abs`` and ``sign`` for unsigned numbers, so their operand becomes an ``int``, and it counts bits in the signed type
of the operand's width.
"""

from __future__ import annotations

import re
from typing import NamedTuple

from crosstl.translator.codegen.builtin_result_types import (
    GLSL_FAMILY,
    builtin_call_result_type,
)

__all__ = [
    "JOINED_CALLS",
    "arithmetic_type",
    "explicit_call_type",
    "is_narrow_vector",
    "literal_type",
    "number_type",
    "with_width_of",
]


class _Number(NamedTuple):
    kind: str
    bits: int
    width: int = 1


_CORE = {
    "int": _Number("i", 32),
    "uint": _Number("u", 32),
    "float": _Number("f", 32),
    "double": _Number("f", 64),
}
_CORE_NAMES = {number: name for name, number in _CORE.items()}
_CORE_VECTORS = {
    ("i", 32): "ivec",
    ("u", 32): "uvec",
    ("f", 32): "vec",
    ("f", 64): "dvec",
}
_CORE_PREFIXES = {prefix: number for number, prefix in _CORE_VECTORS.items()}
_SCALAR = re.compile(r"(?P<kind>int|uint|float)(?P<bits>8|16|32|64)_t")
_VECTOR = re.compile(r"(?P<kind>[iuf])(?P<bits>8|16|32|64)vec(?P<width>[234])")
_CORE_VECTOR = re.compile(r"(?P<prefix>[iud]?vec)(?P<width>[234])")
_LITERAL = re.compile(
    r"(?P<body>0[xX][0-9a-fA-F]+|\d+)(?P<unsigned>[uU])?(?P<width>[sSlL])"
)
_HALF_LITERAL = re.compile(r"[0-9.][0-9.eE+-]*[hH][fF]")

# Functions that convert their arguments to one type.
JOINED_CALLS = frozenset({"min", "max", "clamp"})
_SIGNED_ONLY = frozenset({"abs", "sign"})
_BIT_COUNTS = frozenset({"bitCount", "findLSB", "findMSB"})
# Functions named for their result: its kind, its bits and its width (``None`` is the width of the operand).
_NAMED_RESULTS = {
    "float16BitsToInt16": ("i", 16, None),
    "float16BitsToUint16": ("u", 16, None),
    "int16BitsToFloat16": ("f", 16, None),
    "uint16BitsToFloat16": ("f", 16, None),
    "doubleBitsToInt64": ("i", 64, None),
    "doubleBitsToUint64": ("u", 64, None),
    "int64BitsToDouble": ("f", 64, None),
    "uint64BitsToDouble": ("f", 64, None),
    "packInt2x16": ("i", 32, 1),
    "packInt4x16": ("i", 64, 1),
    "packInt2x32": ("i", 64, 1),
    "packUint2x16": ("u", 32, 1),
    "packUint4x16": ("u", 64, 1),
    "packUint2x32": ("u", 64, 1),
    "packFloat2x16": ("u", 32, 1),
    "unpackInt2x16": ("i", 16, 2),
    "unpackInt4x16": ("i", 16, 4),
    "unpackInt2x32": ("i", 32, 2),
    "unpackUint2x16": ("u", 16, 2),
    "unpackUint4x16": ("u", 16, 4),
    "unpackUint2x32": ("u", 32, 2),
    "unpackFloat2x16": ("f", 16, 2),
}


def number_type(type_name):
    """The kind, bits and width of a GLSL scalar or vector of numbers, or ``None`` for any other type."""
    name = str(type_name or "")
    if name in _CORE:
        return _CORE[name]
    scalar = _SCALAR.fullmatch(name)
    if scalar:
        return _Number(scalar["kind"][0], int(scalar["bits"]))
    vector = _VECTOR.fullmatch(name)
    if vector:
        return _Number(vector["kind"], int(vector["bits"]), int(vector["width"]))
    vector = _CORE_VECTOR.fullmatch(name)
    if vector:
        return _Number(*_CORE_PREFIXES[vector["prefix"]], int(vector["width"]))
    return None


def _spelling(number):
    kind, bits, width = number
    if width == 1:
        name = {"i": "int", "u": "uint", "f": "float"}[kind]
        return _CORE_NAMES.get(number) or f"{name}{bits}_t"
    core = _CORE_VECTORS.get((kind, bits))
    return f"{core}{width}" if core else f"{kind}{bits}vec{width}"


def _joined(numbers):
    """The type at which operands of the types ``numbers`` meet."""
    floats = [number for number in numbers if number.kind == "f"]
    kind, bits, _width = max(
        floats or numbers, key=lambda number: (number.bits, number.kind == "u")
    )
    return _Number(kind, bits, max(number.width for number in numbers))


def _numbers(type_names):
    numbers = [number_type(name) for name in type_names]
    return numbers if numbers and None not in numbers else None


def arithmetic_type(*type_names):
    """The type of an operation on operands of ``type_names``; ``None`` where one is no scalar or vector of numbers."""
    numbers = _numbers(type_names)
    return _spelling(_joined(numbers)) if numbers else None


def is_narrow_vector(type_name):
    """Whether ``type_name`` is a vector of 8- or 16-bit numbers."""
    number = number_type(type_name)
    return number is not None and number.width > 1 and number.bits < 32


def with_width_of(type_name, other):
    """The number type ``type_name`` with as many components as ``other`` has."""
    return _spelling(number_type(type_name)._replace(width=number_type(other).width))


def _stand_in(number):
    """``number`` with 32 bits for an integer, whose built-ins all take."""
    return number if number.kind == "f" else number._replace(bits=32)


def explicit_call_type(name, argument_types):
    """The result type of built-in ``name`` where the width of an operand decides it, or ``None``."""
    named = _NAMED_RESULTS.get(name)
    numbers = _numbers(argument_types)
    if named is not None:
        kind, bits, width = named
        if width is None and not numbers:
            return None
        return _spelling(_Number(kind, bits, width or numbers[0].width))
    if (
        name == "mix"
        and len(argument_types) == 3
        and number_type(argument_types[2]) is None
    ):
        # ``mix(x, y, a)`` with a ``bool`` selects one of the first two.
        return arithmetic_type(*argument_types[:2])
    if not numbers:
        return None
    if name in JOINED_CALLS:
        return _spelling(_joined(numbers))
    first = numbers[0]
    if name in _SIGNED_ONLY and first.kind == "u":
        return _spelling(first._replace(kind="i", bits=32))
    if name in _BIT_COUNTS:
        return _spelling(first._replace(kind="i"))
    if name in _SIGNED_ONLY or name == "bitfieldReverse":
        return _spelling(first)
    if any(number.kind != "f" and number.bits != 32 for number in numbers):
        stand_ins = [_spelling(_stand_in(number)) for number in numbers]
        return builtin_call_result_type(name, stand_ins, GLSL_FAMILY)
    return None


def literal_type(text):
    """The type of a literal with a suffix of an explicit width: ``3s``, ``7us``, ``1UL``, ``0.5hf``; else ``None``."""
    if _HALF_LITERAL.fullmatch(text):
        return "float16_t"
    literal = _LITERAL.fullmatch(text)
    if literal is None:
        return None
    bits = 16 if literal["width"] in "sS" else 64
    return _spelling(_Number("u" if literal["unsigned"] else "i", bits))
