"""The initializers of constant tables that are declared as ``uint`` words.

A pointer of another element type into a constant table reads bytes or words of it, as in
``(constant uchar*)(grid + i)`` with ``constant ulong grid[256] = {...}``. The table is then declared as words
(:mod:`.memory_views`), so its values are written as the words that hold them, with the layout of the source.
"""

from __future__ import annotations

import operator
import struct

from .. import ast as A
from .hub_types import call_name, type_from_name
from .memory_views import _scalar_of, _ViewError, vector_lanes

__all__ = ["constant_words"]

_BINARY = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "|": operator.or_,
    "&": operator.and_,
    "^": operator.xor,
    "<<": operator.lshift,
    ">>": operator.rshift,
}
_UNARY = {"-": operator.neg, "+": operator.pos, "~": operator.invert}
_FLOATS = {16: "<e", 32: "<f", 64: "<d"}


def constant_words(views, element, count, value):
    """The values of the words that hold ``value``, the initializer of ``count`` elements of the shape ``element``."""
    if not isinstance(value, A.ArrayLiteralNode) or len(value.elements) > count:
        raise _ViewError("an initializer that is no list of values")
    stride = views.stride(element)
    data = bytearray(-(-count * stride // 4) * 4)
    for index, item in enumerate(value.elements):
        _write(views, element, item, data, index * stride)
    return list(struct.unpack(f"<{len(data) // 4}I", data))


def _write(views, shape, value, data, offset):
    if shape.form == "struct":
        parts = [(part, start) for _name, part, start in views.members(shape)]
        if call_name(value) == shape.name:
            items = value.arguments
        elif isinstance(value, A.ArrayLiteralNode):
            items = value.elements
        else:
            raise _ViewError("the value of a structure")
        if len(items) > len(parts):
            raise _ViewError("the values of a structure")
        for item, (part, start) in zip(items, parts):
            _write(views, part, item, data, offset + start)
        return
    lanes = vector_lanes(shape)
    if lanes is None:
        # An array, or a matrix as a list of columns.
        part, stride, count = views._parts(shape)
        if not isinstance(value, A.ArrayLiteralNode) or len(value.elements) > count:
            raise _ViewError("the value of an array or a matrix")
        for index, item in enumerate(value.elements):
            _write(views, part, item, data, offset + index * stride)
        return
    kind, bits = _scalar_of(shape)
    if isinstance(value, A.ArrayLiteralNode):
        numbers = [number for item in value.elements for number in _numbers(item)]
    else:
        numbers = _numbers(value)
        if len(numbers) not in (1, lanes):
            raise _ViewError("the value of a vector")
        numbers = numbers * (lanes // len(numbers))
    if len(numbers) > lanes:
        raise _ViewError("the values of a vector")
    for index, number in enumerate(numbers):
        encoded = _encoded(kind, bits, number)
        start = offset + index * len(encoded)
        data[start : start + len(encoded)] = encoded


def _encoded(kind, bits, number):
    if kind == "b":
        return bytes([bool(number)])
    try:
        if kind == "f":
            return struct.pack(_FLOATS[bits], float(number))
        return (int(number) % (1 << bits)).to_bytes(bits // 8, "little")
    except (OverflowError, ValueError, KeyError) as error:
        raise _ViewError(f"the constant {number}") from error


def _converted(scalar, number):
    """``number`` as a value of the scalar type ``scalar``."""
    encoded = _encoded(scalar.kind, scalar.bits, number)
    if scalar.kind == "b":
        return bool(number)
    if scalar.kind == "f":
        return struct.unpack(_FLOATS[scalar.bits], encoded)[0]
    return int.from_bytes(encoded, "little", signed=scalar.kind == "i")


def _is_small(number):
    """Whether ``number`` is an integer that every integer type of 32 bits or more holds, so nothing wraps."""
    return type(number) is int and 0 <= number < 1 << 31  # noqa: E721 - not bool


def _numbers(value):
    """The numbers of the constant scalar or vector ``value``."""
    if isinstance(value, A.LiteralNode) and isinstance(value.value, (int, float)):
        return [value.value]
    if isinstance(value, A.UnaryOpNode) and value.operator in _UNARY:
        try:
            return [_UNARY[value.operator](n) for n in _numbers(value.operand)]
        except TypeError as error:
            raise _ViewError("a constant expression") from error
    if isinstance(value, A.BinaryOpNode) and value.operator in _BINARY:
        left, right = _numbers(value.left), _numbers(value.right)
        if len(left) == len(right) == 1 and all(map(_is_small, (*left, *right))):
            result = _BINARY[value.operator](left[0], right[0])
            if _is_small(result):
                return [result]
    if isinstance(value, A.FunctionCallNode):
        declared = type_from_name(call_name(value) or "")
        if declared is not None:
            numbers = [n for item in value.arguments for n in _numbers(item)]
            numbers = [_converted(declared.scalar, number) for number in numbers]
            if len(numbers) == 1:
                numbers *= declared.lanes
            if len(numbers) == declared.lanes:
                return numbers
    raise _ViewError("a value that is no constant")
