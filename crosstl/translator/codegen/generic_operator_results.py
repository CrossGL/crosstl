"""The type that operators and built-in functions give their operands, for the type arguments of a generic call."""

from __future__ import annotations

import re

from ..semantics.hub_types import arithmetic_result, promote, type_from_name
from ..semantics.lane_reads import type_spelling
from .generic_vector_deduction import vector_element_and_size

__all__ = [
    "joined_type_name",
    "operand_typed_arguments",
    "operator_result_type_name",
    "unary_result_type_name",
]

_COMPARISONS = frozenset({"==", "!=", "<", ">", "<=", ">="})
_LOGICAL = frozenset({"&&", "||", "^^"})
_BITWISE = frozenset({"&", "|", "^"})
# The built-in functions whose result has the type of all their arguments, or of the first one.
_JOINED = frozenset({"min", "max", "clamp"})
_FIRST = frozenset("""
    abs sign mix lerp floor ceil trunc round roundEven fract frac sqrt rsqrt inversesqrt exp exp2 exp10 log log2 log10
    pow sin cos tan asin acos atan atan2 sinh cosh tanh asinh acosh atanh fmod mod saturate normalize fma mad reflect
    refract cross reversebits bitfieldReverse
    """.split())
_BFLOAT = frozenset({"bfloat", "bfloat16", "bfloat16_t"})
_MATRIX = re.compile(r"d?mat([234])(?:x([234]))?")


def operator_result_type_name(operator, left_name, right_name):
    """The name of the type of ``left operator right``, or ``None`` where an operand's type is not known.

    The operands take the usual arithmetic conversions, so ``int * uint`` is ``uint``.
    """
    left = type_from_name(str(left_name)) if left_name else None
    right = type_from_name(str(right_name)) if right_name else None
    if operator in _LOGICAL:
        return "bool"
    if left is None or right is None:
        return _bfloat_result(left_name, right_name) or _matrix_result(
            left_name, left, right_name, right
        )
    if operator in _COMPARISONS:
        lanes = max(left.lanes, right.lanes)
        return "bool" if lanes == 1 else f"bvec{lanes}"
    if operator in ("<<", ">>"):
        result = left if left.lanes > 1 else promote(left)
    elif left == right and (
        left.lanes > 1 or left.kind == "b" and operator in _BITWISE
    ):
        # Only scalars narrower than ``int`` are promoted.
        result = left
    else:
        result = arithmetic_result(left, right)
    if result == left:
        return left_name
    if result == right:
        return right_name
    return type_spelling(result)


def _bfloat_result(left_name, right_name):
    """The type of ``bfloat`` with another number: ``float`` beside a ``float``, itself beside an integer."""
    names = [str(left_name), str(right_name)]
    shapes = [vector_element_and_size(name) or (name, 1) for name in names]
    narrow = [element in _BFLOAT for element, _lanes in shapes]
    if narrow.count(True) != 1:
        return None
    other_element, _lanes = shapes[narrow.index(False)]
    other = type_from_name(other_element)
    lanes = max(size for _element, size in shapes)
    if other is None or other.kind == "f" and other.bits < 32:
        return None  # C++ orders neither of ``bfloat`` and ``half`` before the other.
    if other.kind == "f":
        return type_spelling(other.with_lanes(lanes))
    name, (_element, own_lanes) = (
        names[narrow.index(True)],
        shapes[narrow.index(True)],
    )
    return name if own_lanes == lanes else None


def _matrix_result(left_name, left, right_name, right):
    """The type of a matrix times a vector or a scalar, whose type is known, in either order."""
    matrix_name, other, other_name = (
        (left_name, right, right_name)
        if left is None
        else (right_name, left, left_name)
    )
    matrix = _MATRIX.fullmatch(str(matrix_name))
    if matrix is None or other is None:
        return None
    if other.lanes == 1:
        return matrix_name
    columns, rows = matrix.group(1), matrix.group(2) or matrix.group(1)
    lanes = int(rows if left is None else columns)
    return (
        other_name if lanes == other.lanes else type_spelling(other.with_lanes(lanes))
    )


def unary_result_type_name(operator, name):
    """The name of the type of ``-x``, ``~x``, ``!x``, ``x++`` or ``--x`` for an ``x`` of the type ``name``."""
    operand = type_from_name(str(name)) if name else None
    if operand is None:
        return name if operator in ("+", "-") else None
    if operator == "!":
        return "bool" if operand.lanes == 1 else name
    if operator in ("+", "-", "~") and operand.lanes == 1:
        promoted = promote(operand)
        return name if promoted == operand else type_spelling(promoted)
    return name if operator in ("+", "-", "~", "++", "--") else None


def operand_typed_arguments(function):
    """How many leading arguments of the built-in ``function`` give its result their type."""
    if function in _JOINED:
        return None
    return 1 if function in _FIRST else 0


def joined_type_name(names):
    """The name of the type that all of ``names`` convert to, or ``None``."""
    result = names[0]
    for name in names[1:]:
        if name != result:
            result = operator_result_type_name("+", result, name) or result or name
    return result
