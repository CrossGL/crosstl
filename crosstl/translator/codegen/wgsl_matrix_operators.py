"""WGSL helper functions for matrix operators that a constructor expression cannot write.

WGSL adds and subtracts two matrices and multiplies them (WGSL section 8.7), but it has no ``/`` on matrices and no
operator between a matrix and a scalar other than ``*``. The generator writes those by column where the operands can
be repeated::

    mat2x2<f32>(m[0] + s, m[1] + s)

An operand with a side effect, such as a call, must be evaluated once, so the expression becomes a call of a function
that takes both operands. Two matrices divide the same way::

    fn crosstl_matrix_divide_mat2x2_f32(a: mat2x2<f32>, b: mat2x2<f32>) -> mat2x2<f32> {
        return mat2x2<f32>(a[0] / b[0], a[1] / b[1]);
    }
"""

from __future__ import annotations

__all__ = [
    "wgsl_matrix_operator_call",
    "wgsl_matrix_operator_helpers",
    "wgsl_outer_product_call",
]

_NAMES = {"+": "add", "-": "subtract", "*": "multiply", "/": "divide"}


def wgsl_matrix_operator_call(codegen, operator, shape, left, right, scalar=None):
    """A call that applies ``operator`` to the rendered operands ``left`` and ``right`` component by component.

    ``shape`` is the matrix's ``(element, columns, rows)``. ``scalar`` is ``"left"`` or ``"right"`` where that operand
    is a scalar of the element type.
    """
    element, columns, rows = shape
    suffix = f"_scalar_{scalar}" if scalar else ""
    name = codegen.safe_wgsl_identifier(
        f"crosstl_matrix_{_NAMES[operator]}{suffix}_mat{columns}x{rows}_{element}"
    )
    codegen._matrix_operator_helpers.setdefault(name, (operator, shape, scalar))
    return f"{name}({left}, {right})"


def wgsl_outer_product_call(codegen, shape, column, row):
    """A call for ``outerProduct(column, row)``, whose result has ``shape``."""
    element, columns, rows = shape
    name = codegen.safe_wgsl_identifier(
        f"crosstl_outer_product_mat{columns}x{rows}_{element}"
    )
    codegen._matrix_operator_helpers.setdefault(name, ("outer", shape, None))
    return f"{name}({column}, {row})"


def wgsl_matrix_operator_helpers(codegen):
    """The functions the generated calls use, in the order of their first call."""
    return "\n\n".join(
        _helper(name, *arguments)
        for name, arguments in codegen._matrix_operator_helpers.items()
    )


def _helper(name, operator, shape, scalar):
    element, columns, rows = shape
    matrix = f"mat{columns}x{rows}<{element}>"
    if operator == "outer":
        # outerProduct(c, r)[j] == c * r[j] (GLSL 4.60 section 8.6).
        parts = ", ".join(f"a * b[{index}]" for index in range(columns))
        return (
            f"fn {name}(a: vec{rows}<{element}>, b: vec{columns}<{element}>) -> {matrix} {{\n"
            f"    return {matrix}({parts});\n"
            "}"
        )
    left_type = element if scalar == "left" else matrix
    right_type = element if scalar == "right" else matrix
    parts = ", ".join(
        f"{'a' if scalar == 'left' else f'a[{index}]'} {operator} "
        f"{'b' if scalar == 'right' else f'b[{index}]'}"
        for index in range(columns)
    )
    return (
        f"fn {name}(a: {left_type}, b: {right_type}) -> {matrix} {{\n"
        f"    return {matrix}({parts});\n"
        "}"
    )
