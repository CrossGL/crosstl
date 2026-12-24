"""Componentwise matrix arithmetic in Rust output (GLSL 4.60 section 5.9).

glam adds and subtracts two matrices and scales a matrix by a scalar, and its ``*`` of two matrices is the linear
algebra product. It has no sum, difference or quotient of a scalar and a matrix, no quotient of two matrices and no
componentwise product, so ``m + 1.0`` and ``a / b`` did not compile and ``matrixCompMult`` was refused. A scalar
operand of ``+`` and ``-`` becomes a matrix that repeats it; quotients and componentwise products are written column
by column.
"""

from __future__ import annotations

from .assignment_values import is_reevaluable_place
from .rust_gpu_spelling import GLAM_AXES


class RustMatrixArithmeticMixin:
    """Lower the componentwise matrix operations that glam does not define."""

    def square_matrix_type_info(self, type_name):
        """The matrix info of a type that glam has, a square matrix, else ``None``."""
        info = self.matrix_type_info(type_name)
        return info if info and info["columns"] == info["rows"] else None

    def generate_repeated_matrix(self, expr, source_type, matrix_type):
        """A ``matrix_type`` whose every component is the scalar ``expr``."""
        info = self.matrix_type_info(matrix_type)
        value = self.generate_binary_composite_operand(expr, source_type, matrix_type)
        count = info["columns"] * info["rows"]
        return f"{self.map_type(matrix_type)}::from_cols_array(&[{value}; {count}])"

    def generate_columnwise_matrix(self, left, right, operator, matrix_type):
        """``left operator right`` column by column; each operand is Rust text and whether it is a matrix."""
        info = self.matrix_type_info(matrix_type)
        columns = []
        for axis in GLAM_AXES[: info["columns"]]:
            sides = [
                f"{name}.{axis}" if is_matrix else name
                for name, (_text, is_matrix) in zip(("__a", "__b"), (left, right))
            ]
            columns.append(f"{sides[0]} {operator} {sides[1]}")
        # No type names __b's scalar, and a literal's type comes from the vector it divides.
        return (
            f"{{ let __a = {left[0]}; let __b = {right[0]}; "
            f"{self.map_type(matrix_type)}::from_cols({', '.join(columns)}) }}"
        )

    def generate_componentwise_matrix_expression(
        self, left_expr, right_expr, left_type, right_type, operator
    ):
        """``left_expr operator right_expr`` with a matrix operand where glam lacks the operator, else ``None``."""
        left_matrix = self.square_matrix_type_info(left_type)
        right_matrix = self.square_matrix_type_info(right_type)
        if left_matrix and right_matrix:
            if operator != "/" or left_matrix != right_matrix:
                return None
            return self.generate_columnwise_matrix(
                (self.generate_expression(left_expr), True),
                (self.generate_expression(right_expr), True),
                "/",
                left_type,
            )
        # A double scalar makes the result of a float matrix a double matrix.
        matrix_type = self.promoted_matrix_scalar_type(left_type, right_type)
        if operator not in {"+", "-", "/"} or (left_matrix and operator == "/"):
            return None
        if not (left_matrix or right_matrix) or matrix_type is None:
            return None
        if operator == "/":
            left, right = (
                self.generate_binary_composite_operand(expr, source_type, matrix_type)
                for expr, source_type in (
                    (left_expr, left_type),
                    (right_expr, right_type),
                )
            )
            return self.generate_columnwise_matrix(
                (left, False), (right, True), "/", matrix_type
            )
        left, right = (
            (
                self.generate_binary_composite_operand(expr, source_type, matrix_type)
                if matrix
                else self.generate_repeated_matrix(expr, source_type, matrix_type)
            )
            for expr, source_type, matrix in (
                (left_expr, left_type, left_matrix),
                (right_expr, right_type, right_matrix),
            )
        )
        return f"({left} {operator} {right})"

    def generate_componentwise_matrix_product(self, func_name, args):
        """``matrixCompMult(a, b)`` of two square matrices, else ``None``."""
        if func_name != "matrixCompMult" or len(args or []) != 2:
            return None
        left_type, right_type = (self.expression_result_type(arg) for arg in args)
        info = self.square_matrix_type_info(left_type)
        if info is None or info != self.square_matrix_type_info(right_type):
            return None
        left, right = (self.generate_expression(arg) for arg in args)
        return self.generate_columnwise_matrix(
            (left, True), (right, True), "*", left_type
        )

    def generate_matrix_compound_assignment(self, target, value, operator):
        """``m += s``, ``m -= s`` and ``m /= n``, which glam has no operator for, else ``None``."""
        if operator not in {"+=", "-=", "/="}:
            return None
        target_type = self.expression_result_type(target)
        value_type = self.expression_result_type(value)
        if self.square_matrix_type_info(target_type) is None:
            return None
        if self.normalize_scalar_type(value_type):
            if operator == "/=":
                return None
            lhs = self.generate_assignment_target_expression(target)
            rhs = self.generate_repeated_matrix(value, value_type, target_type)
            return f"{lhs} {operator} {rhs}"
        if operator != "/=" or self.square_matrix_type_info(value_type) is None:
            return None
        if not is_reevaluable_place(target):
            return self.refuse_lowering(
                "matrix /= matrix: the target has side effects and would be evaluated twice"
            )
        quotient = self.generate_componentwise_matrix_expression(
            target, value, target_type, value_type, "/"
        )
        lhs = self.generate_assignment_target_expression(target)
        return quotient and f"{lhs} = {quotient}"
