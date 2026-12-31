"""Result types of the built-in functions whose result does not follow from arithmetic on all their operands."""

from __future__ import annotations

from .. import ast as A

__all__ = ["builtin_result", "matrix_value", "matrix_vector_product"]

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
        matrix = matrix_value(scope, arguments[0])
        return matrix[0].scalar if matrix is not None else None
    if name == "mul" and len(arguments) == 2:
        return _vector_product(scope, *arguments)
    return None


def matrix_value(scope, expr):
    """``(column, columns)`` of an expression whose value is a matrix: the type of a column and how many there are."""
    from .hub_types import (
        _GLSL_MATRIX,
        _MATRIX_ELEMENTS,
        _matrix_column,
        _matrix_columns,
        call_name,
    )

    if isinstance(expr, A.FunctionCallNode):
        name, arguments = call_name(expr), expr.arguments or []
        if name not in scope.functions:
            constructed = _GLSL_MATRIX.fullmatch(name)
            if constructed is not None:
                prefix, columns, rows = constructed.groups()
                column = _MATRIX_ELEMENTS[prefix].with_lanes(int(rows or columns))
                return column, int(columns)
            if name in ("inverse", "matrixCompMult", "transpose") and arguments:
                shape = matrix_value(scope, arguments[0])
                if shape is None or name != "transpose":
                    return shape
                return shape[0].with_lanes(shape[1]), shape[0].lanes
            if name == "outerProduct" and len(arguments) == 2:
                column, row = (scope.infer(argument) for argument in arguments)
                return (column, row.lanes) if column and row else None
            if name == "mul" and len(arguments) == 2:
                return _matrix_product(scope, *arguments)
    if isinstance(expr, A.UnaryOpNode) and expr.op in ("+", "-"):
        return matrix_value(scope, expr.operand)
    if isinstance(expr, A.TernaryOpNode):
        return matrix_value(scope, expr.true_expr) or matrix_value(
            scope, expr.false_expr
        )
    if isinstance(expr, A.BinaryOpNode) and expr.op in ("+", "-", "*", "/"):
        if expr.op == "*":
            return _matrix_product(scope, expr.left, expr.right)
        return matrix_value(scope, expr.left) or matrix_value(scope, expr.right)
    declared = (
        expr.constructor_type
        if isinstance(expr, A.ConstructorNode)
        else scope.node_type(expr)
    )
    column = _matrix_column(declared)
    return None if column is None else (column, _matrix_columns(declared))


def _matrix_product(scope, left, right):
    """The value of ``left * right`` where it is a matrix: the product of two matrices or of a matrix and a scalar."""
    matrices = [matrix_value(scope, operand) for operand in (left, right)]
    if None not in matrices:
        return matrices[0][0], matrices[1][1]
    if matrices == [None, None]:
        return None
    other = scope.infer(right if matrices[1] is None else left)
    return (
        matrices[0] or matrices[1] if other is not None and other.lanes == 1 else None
    )


def _vector_product(scope, left, right):
    """HLSL's ``mul`` of a matrix and a vector and of two vectors."""
    vectors = [scope.infer(operand) for operand in (left, right)]
    if all(value is not None and value.lanes > 1 for value in vectors):
        return vectors[0].scalar
    return matrix_vector_product(scope, left, right, vectors)


def matrix_vector_product(scope, left, right, values):
    """The type of ``m * v`` or ``v * m``, or ``None``; ``values`` are the types of the operands that are no matrix."""
    vector_first = values[0] is not None
    vector = values[0] or values[1]
    if vector is None or vector.lanes == 1:
        return None
    matrix = matrix_value(scope, right if vector_first else left)
    if matrix is None:
        return None
    column, columns = matrix
    if vector_first:
        return column.with_lanes(columns) if column.lanes == vector.lanes else None
    return column if columns == vector.lanes else None
