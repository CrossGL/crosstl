"""Result types of the built-in functions whose result does not follow from arithmetic on all their operands."""

from __future__ import annotations

import re

from .. import ast as A

__all__ = ["builtin_result", "matrix_vector_product"]

# reflect(I, N), refract(I, N, eta), ddx(v), bitfieldExtract(v, offset, bits): the type of the first operand.
_FIRST_OPERAND = frozenset("""
    reflect refract faceforward faceForward cross frac rcp modf bitfieldExtract bitfieldInsert
    dFdx dFdy dFdxCoarse dFdyCoarse dFdxFine dFdyFine fwidth fwidthCoarse fwidthFine
    ddx ddy ddx_coarse ddy_coarse ddx_fine ddy_fine
    """.split())
# Functions on integers that compute in the type of their operands (:mod:`.fixed_width_math`).
_FIXED_WIDTH = frozenset("addsat hadd madhi madsat mulhi rhadd rotate subsat".split())
# GLSL's comparisons of vectors, one boolean for each lane.
_LANE_TESTS = frozenset(
    "lessThan lessThanEqual greaterThan greaterThanEqual equal notEqual not".split()
)
_PACKS = frozenset(
    "packUnorm4x8 packSnorm4x8 packUnorm2x16 packSnorm2x16 packHalf2x16".split()
)
_UNPACKED_LANES = {
    "unpackUnorm4x8": 4,
    "unpackSnorm4x8": 4,
    "unpackUnorm2x16": 2,
    "unpackSnorm2x16": 2,
    "unpackHalf2x16": 2,
}
_HALF_UNPACKS = frozenset({"unpack_unorm2x16_to_half", "unpack_snorm2x16_to_half"})
_SQUARE_MATRIX = re.compile(r"mat([234])(?:x\1)?")


def builtin_result(name, scope, arguments):
    """The type of the built-in call ``name(arguments)``, or ``None`` when this table does not have it."""
    from .hub_types import BOOL, FLOAT32, UINT32, HubType
    from .wide_bit_casts import WIDE_BIT_CASTS

    if name in WIDE_BIT_CASTS:
        return WIDE_BIT_CASTS[name][1]
    if name in _PACKS:
        return UINT32
    if name in _UNPACKED_LANES:
        return FLOAT32.with_lanes(_UNPACKED_LANES[name])
    if name in _HALF_UNPACKS:
        return HubType("f", 16, 2)
    if (name in _FIRST_OPERAND or name in _FIXED_WIDTH) and arguments:
        return scope.infer(arguments[0])
    if name == "absdiff" and arguments:
        operand = scope.infer(arguments[0])
        # The distance of two ``short`` is a ``ushort`` (MSL section 6.4).
        return HubType("u", operand.bits, operand.lanes) if operand else None
    if name in _LANE_TESTS and arguments:
        operand = scope.infer(arguments[0])
        return BOOL.with_lanes(operand.lanes) if operand is not None else None
    if name == "determinant" and arguments:
        column = _square_column(scope, arguments[0])
        return column.scalar if column is not None else None
    if name == "mul" and len(arguments) == 2:
        return _vector_product(scope, *arguments)
    return None


def _square_column(scope, matrix):
    """The type of a column of a square matrix, or ``None``."""
    from .hub_types import FLOAT32, _matrix_column, call_name

    if isinstance(matrix, A.FunctionCallNode):
        constructed = _SQUARE_MATRIX.fullmatch(call_name(matrix))
        if constructed is not None:
            return FLOAT32.with_lanes(int(constructed.group(1)))
    declared = scope.node_type(matrix)
    if getattr(declared, "rows", None) != getattr(declared, "cols", None):
        return None
    return _matrix_column(declared)


def _vector_product(scope, left, right):
    """HLSL's ``mul`` of a square matrix and a vector, whose result has the vector's type, and of two vectors."""
    vectors = [scope.infer(operand) for operand in (left, right)]
    if all(value is not None and value.lanes > 1 for value in vectors):
        return vectors[0].scalar
    return matrix_vector_product(scope, left, right)


def matrix_vector_product(scope, left, right):
    """The type of ``m * v`` or ``v * m`` for a square matrix, or ``None``."""
    for matrix, operand in ((left, right), (right, left)):
        vector = scope.infer(operand)
        if vector is None or vector.lanes == 1:
            continue
        column = _square_column(scope, matrix)
        if column is not None and column.lanes == vector.lanes:
            return column
    return None
