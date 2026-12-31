"""HLSL text for a CrossGL brace list ``{...}`` that initializes a matrix.

GLSL 4.60 section 4.1.11 makes each element of a matrix initializer list one column: a nested
list or a vector, as in ``mat2 m = {vec2(1.0, 0.0), vec2(0.0, x)}``. CrossGL also accepts a flat
list of scalars, which fills the columns in order. Missing trailing elements are zero.

HLSL constructors fill rows. Scalars without side effects are written in row order. For others,
``transpose(float2x2(...))`` keeps the elements in evaluation order. A vector column is
passed whole: an HLSL matrix constructor takes vectors and spreads their components.
"""

from __future__ import annotations

import re

from ..ast import ArrayLiteralNode
from ..semantics.rewrite import is_pure
from .gpu_device_globals import matching_parenthesis

__all__ = (
    "hlsl_matrix_aggregate_initializer",
    "hlsl_matrix_components",
    "without_double_transpose",
)

_DOUBLE = "transpose(transpose("
_WHOLE_VALUE = re.compile(r"\w+(\(.*\))?", re.DOTALL)


def without_double_transpose(text, functions=()):
    """``m`` for ``transpose(transpose(m))``, as in ``transpose`` of a matrix whose columns the program names.

    ``functions`` are the names of the program's own functions."""
    if not text.startswith(_DOUBLE) or "transpose" in functions:
        return text
    outer, inner = len("transpose"), len(_DOUBLE) - 1
    if (
        matching_parenthesis(text, outer) != len(text) - 1
        or matching_parenthesis(text, inner) != len(text) - 2
    ):
        return text
    value = text[inner + 1 : -2]
    opening = value.find("(")
    whole = _WHOLE_VALUE.fullmatch(value) and (
        opening < 0 or matching_parenthesis(value, opening) == len(value) - 1
    )
    return value if whole else f"({value})"


def _is_pure(element):
    if isinstance(element, ArrayLiteralNode):
        return all(map(is_pure, element.elements or ()))
    return is_pure(element)


def hlsl_matrix_components(scalar, rows, columns, elements, rendered):
    """Arrange the components by row, including any trailing zero padding.

    They stay in the order of the columns, in a transposed matrix, when their evaluation has side effects.
    """
    if len(rendered) == rows * columns and all(map(_is_pure, elements)):
        by_row = (
            rendered[column * rows + row]
            for row in range(rows)
            for column in range(columns)
        )
        return f"{scalar}{rows}x{columns}({', '.join(by_row)})"
    return f"transpose({scalar}{columns}x{rows}({', '.join(rendered)}))"


def _is_column(codegen, element):
    if isinstance(element, ArrayLiteralNode):
        return True
    width = codegen.expression_component_count(element)
    return width is not None and width > 1


def _zeros(codegen, node, component_type, count):
    return [
        codegen.hlsl_value_initialized_expression(node, component_type)
        for _index in range(count)
    ]


def _column(codegen, expr, column, mapped_type, component_type, rows):
    """The HLSL constructor arguments of one column: its components, padded to ``rows``."""
    if isinstance(column, ArrayLiteralNode):
        elements = list(getattr(column, "elements", []) or [])
        if len(elements) > rows:
            codegen.hlsl_aggregate_error(
                column,
                expected_type=mapped_type,
                reason="element-count-mismatch",
                expected_element_count=rows,
            )
        rendered = [
            codegen.generate_expression_with_expected(element, component_type)
            for element in elements
        ]
        return rendered + _zeros(codegen, column, component_type, rows - len(elements))
    width = codegen.expression_component_count(column)
    if width != rows:
        codegen.hlsl_aggregate_error(
            expr,
            expected_type=mapped_type,
            reason="matrix-shape-mismatch",
            detail=(
                f"a matrix column must be a list or a vector of {rows} components, "
                f"got {width if width is not None else 'an unknown number of'} components"
            ),
        )
    column_type = f"{component_type}{rows}"
    return [codegen.generate_expression_with_expected(column, column_type)]


def hlsl_matrix_aggregate_initializer(codegen, expr, mapped_type):
    """Lower ``{...}`` for the HLSL matrix ``mapped_type``, or return ``None`` for another type."""
    dimensions = codegen.hlsl_matrix_dimensions(mapped_type)
    if dimensions is None:
        return None
    if codegen.hlsl_is_zero_aggregate_initializer(expr):
        return codegen.hlsl_value_initialized_expression(expr, mapped_type)

    component_type, rows, columns = dimensions
    elements = list(getattr(expr, "elements", []) or [])
    column_wise = [_is_column(codegen, element) for element in elements]
    rendered = []
    if any(column_wise):
        if not all(column_wise):
            codegen.hlsl_aggregate_error(
                expr,
                expected_type=mapped_type,
                reason="matrix-shape-mismatch",
                detail="matrix columns cannot mix nested and flat initializer elements",
            )
        if len(elements) > columns:
            codegen.hlsl_aggregate_error(
                expr,
                expected_type=mapped_type,
                reason="element-count-mismatch",
                expected_element_count=columns,
            )
        for column in elements:
            rendered.extend(
                _column(codegen, expr, column, mapped_type, component_type, rows)
            )
        missing = (columns - len(elements)) * rows
    else:
        expected_count = rows * columns
        if len(elements) > expected_count:
            codegen.hlsl_aggregate_error(
                expr,
                expected_type=mapped_type,
                reason="element-count-mismatch",
                expected_element_count=expected_count,
            )
        rendered.extend(
            codegen.generate_expression_with_expected(element, component_type)
            for element in elements
        )
        missing = expected_count - len(elements)
    rendered.extend(_zeros(codegen, expr, component_type, missing))
    return hlsl_matrix_components(component_type, rows, columns, elements, rendered)
