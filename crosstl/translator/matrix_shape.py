"""Shape of CrossGL matrix types.

CrossGL matrices follow GLSL (GLSL 4.60 section 4.1.6): ``matCxR`` has C columns and R rows,
constructors fill it in column-major order, ``m[i]`` is column ``i``, ``m * v`` multiplies a
column vector and ``m.length()`` is the column count. ``MatrixType.cols`` and
``MatrixType.rows`` carry those two numbers.
"""

from __future__ import annotations

import re

_CROSSGL_MATRIX = re.compile(r"(d?)mat([234])(?:x([234]))?")
# Square ``floatNxN`` and ``doubleNxN`` are aliases of ``matN`` and ``dmatN``; the non-square ones have no single shape
# and are refused (:mod:`.semantics.matrix_spellings`).
_SQUARE_ALIAS = re.compile(r"(float|double)([234])x\2")


def crossgl_matrix_shape(spelling):
    """Return ``(scalar, columns, rows)`` for a CrossGL matrix spelling, or ``None``."""
    text = str(spelling or "").strip()
    alias = _SQUARE_ALIAS.fullmatch(text)
    if alias is not None:
        size = int(alias.group(2))
        return alias.group(1), size, size
    match = _CROSSGL_MATRIX.fullmatch(text)
    if match is None:
        return None
    columns = int(match.group(2))
    rows = int(match.group(3) or match.group(2))
    return ("double" if match.group(1) else "float"), columns, rows


def crossgl_matrix_spelling(columns, rows, scalar="float", *, short_square=True):
    """The CrossGL spelling of a ``columns`` x ``rows`` matrix of ``scalar``."""
    prefix = "dmat" if scalar in {"double", "f64"} else "mat"
    if short_square and columns == rows:
        return f"{prefix}{columns}"
    return f"{prefix}{columns}x{rows}"


# ``float4`` and ``double4`` are other names of ``vec4`` and ``dvec4``.
_CROSSGL_VECTOR = re.compile(r"(?:(d?)vec|(float|double))([234])")


def _vector_shape(spelling):
    match = _CROSSGL_VECTOR.fullmatch(str(spelling or "").strip())
    if match is None:
        return None
    double = match.group(1) or match.group(2) == "double"
    return ("double" if double else "float"), int(match.group(3))


def _vector_spelling(scalar, width):
    return f"{'d' if scalar == 'double' else ''}vec{width}"


def crossgl_linear_algebra_product_type(left, right):
    """Result spelling of ``left * right`` when either operand is a CrossGL matrix.

    ``matCxR * vecC`` is a ``vecR``, ``vecR * matCxR`` a ``vecC`` and ``matCxR * matKxC`` a
    ``matKxR``. Returns ``None`` when neither operand is a matrix or the shapes do not
    conform; scalar operands keep the matrix type.
    """
    left_matrix = crossgl_matrix_shape(left)
    right_matrix = crossgl_matrix_shape(right)
    if left_matrix is None and right_matrix is None:
        return None
    if left_matrix is not None and right_matrix is not None:
        scalar, inner, rows = left_matrix
        _, columns, right_rows = right_matrix
        if right_rows != inner:
            return None
        return crossgl_matrix_spelling(columns, rows, scalar)
    if left_matrix is not None:
        scalar, columns, rows = left_matrix
        vector = _vector_shape(right)
        if vector is None:
            return (
                str(left).strip() if str(right).strip() in {"float", "double"} else None
            )
        return _vector_spelling(scalar, rows) if vector[1] == columns else None
    scalar, columns, rows = right_matrix
    vector = _vector_shape(left)
    if vector is None:
        return str(right).strip() if str(left).strip() in {"float", "double"} else None
    return _vector_spelling(scalar, columns) if vector[1] == rows else None


def crossgl_matrix_function_type(name, arguments, type_of):
    """Result spelling of the built-in function ``name`` that gives a matrix, or ``None``.

    ``type_of`` gives the spelling of the type of one of ``arguments``.
    """
    if name not in {"transpose", "inverse", "matrixCompMult", "outerProduct"}:
        return None
    types = [type_of(argument) for argument in arguments]
    if name == "outerProduct":
        shapes = [_vector_shape(spelling) for spelling in types]
        if len(shapes) != 2 or None in shapes:
            return None
        return crossgl_matrix_spelling(shapes[1][1], shapes[0][1], shapes[0][0])
    shape = crossgl_matrix_shape(types[0]) if types else None
    if name != "transpose" or shape is None:
        return types[0] if shape is not None else None
    scalar, columns, rows = shape
    return crossgl_matrix_spelling(rows, columns, scalar)


_CROSSGL_SCALARS = frozenset({"float", "double", "int", "uint", "half"})


def crossgl_matrix_componentwise_type(operator, left, right):
    """Result spelling of a componentwise ``+``, ``-`` or ``/`` with a CrossGL matrix operand.

    A matrix and a scalar, or two matrices of one shape, give that matrix type (GLSL 4.60
    section 5.9). Returns ``None`` for any other operator, for operands without a matrix and
    for operands that do not conform.
    """
    if operator not in {"+", "-", "/"}:
        return None
    left_matrix = crossgl_matrix_shape(left)
    right_matrix = crossgl_matrix_shape(right)
    if left_matrix is None and right_matrix is None:
        return None
    if left_matrix is not None and right_matrix is not None:
        if left_matrix != right_matrix:
            return None
        return crossgl_matrix_spelling(left_matrix[1], left_matrix[2], left_matrix[0])
    matrix, other = (
        (left_matrix, right) if left_matrix is not None else (right_matrix, left)
    )
    if str(other or "").strip() not in _CROSSGL_SCALARS:
        return None
    return crossgl_matrix_spelling(matrix[1], matrix[2], matrix[0])


def matrix_type_spelling(type_node, scalar="float", *, short_square=True):
    """The CrossGL spelling of a ``MatrixType`` node.

    Other nodes that carry ``rows`` and ``cols`` (cooperative matrices) keep their own
    ``rows x cols`` order, so callers can use this on either.
    """
    if type(type_node).__name__ != "MatrixType":
        prefix = "dmat" if scalar in {"double", "f64"} else "mat"
        if short_square and type_node.rows == type_node.cols:
            return f"{prefix}{type_node.rows}"
        return f"{prefix}{type_node.rows}x{type_node.cols}"
    return crossgl_matrix_spelling(
        type_node.cols, type_node.rows, scalar, short_square=short_square
    )


def length_method_object(func_expr, args):
    """The object ``x`` of a ``x.length()`` call, or ``None`` for any other callee."""
    if args or type(func_expr).__name__ != "MemberAccessNode":
        return None
    if getattr(func_expr, "member", None) != "length":
        return None
    return getattr(func_expr, "object_expr", getattr(func_expr, "object", None))
