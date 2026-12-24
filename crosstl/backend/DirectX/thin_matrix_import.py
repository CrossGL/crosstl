"""Import of HLSL matrices with one row or one column.

CrossGL matrices have two to four rows and columns, so ``float1x3`` and ``float3x1`` import as ``vec3`` and
``float1x1`` as ``float``. A subscript of such a matrix still names a row first: ``m[0][2]`` is component 2 of a
``float1x3`` and ``m[2][0]`` is component 2 of a ``float3x1``. The product of a column and a row is a matrix.
"""

from __future__ import annotations

import re

from ..common_ast import ArrayAccessNode, FunctionCallNode

__all__ = ["HLSLThinMatrixMixin"]

_THIN_MATRIX = re.compile(
    r"(float|half|fixed|double|min16float|min10float|float16_t|int|uint|bool|"
    r"min16int|min12int|int16_t|min16uint|uint16_t)([1-4])x([1-4])"
)


class HLSLThinMatrixMixin:
    """Members of ``HLSLToCrossGLConverter`` for one-row and one-column matrices."""

    def thin_matrix_type_shape(self, raw_type):
        """``(scalar, rows, cols)`` of a matrix type with one row or one column, else ``None``."""
        if not raw_type:
            return None
        text = self.resolve_type_alias(str(raw_type).strip())
        if text.startswith("matrix<") and text.endswith(">"):
            args = self.split_generic_arguments(text[len("matrix<") : -1])
            sizes = [self.parse_template_dimension(arg) for arg in args[1:3]]
            if len(sizes) != 2 or None in sizes:
                return None
            shape = (self.resolve_type_alias(args[0]), *sizes)
        else:
            match = _THIN_MATRIX.fullmatch(text)
            if match is None:
                return None
            shape = (match[1], int(match[2]), int(match[3]))
        return shape if 1 in shape[1:] else None

    def thin_matrix_shape(self, expr):
        if isinstance(expr, FunctionCallNode) and isinstance(expr.name, str):
            shape = self._thin_call_shape(expr)
            if shape is not None:
                return shape
        if self.matrix_operand_is_array(expr):
            return None
        try:
            return self.thin_matrix_type_shape(self.expression_value_raw_type(expr))
        except ValueError:
            return None

    def _thin_call_shape(self, expr):
        """The shape of a ``transpose`` or ``mul`` that gives one row or one column."""
        name = self.normalize_hlsl_intrinsic_name(expr.name)
        args = list(expr.args or [])
        if name in self.source_function_names:
            return None
        if name == "transpose" and len(args) == 1:
            shape = self.thin_matrix_shape(args[0])
            return None if shape is None else (shape[0], shape[2], shape[1])
        if name != "mul" or len(args) != 2:
            return None
        left, right = (
            self.matrix_expression_shape(arg) or self.thin_matrix_shape(arg)
            for arg in args
        )
        if left is None or right is None or 1 not in (left[1], right[2]):
            return None
        return left[0], left[1], right[2]

    def thin_matrix_row_raw_type(self, raw_type):
        """The type of ``m[i]``: one component per column."""
        shape = self.thin_matrix_type_shape(raw_type)
        if shape is None:
            return None
        return shape[0] if shape[2] == 1 else f"{shape[0]}{shape[2]}"

    def _thin_component(self, matrix, shape, row, column, is_main):
        rendered = self.postfix_operand(
            matrix, self.generate_expression(matrix, is_main)
        )
        _scalar, rows, columns = shape
        if rows == columns == 1:
            return rendered
        return f"{rendered}[{column if rows == 1 else row}]"

    def thin_matrix_index_expression(self, expr, is_main):
        """``m[row]`` and ``m[row][column]`` of a one-row or one-column matrix, else ``None``."""
        inner = expr.array
        if isinstance(inner, ArrayAccessNode):
            shape = self.thin_matrix_shape(inner.array)
            if shape is not None:
                return self._thin_component(
                    inner.array,
                    shape,
                    self.generate_expression(inner.index, is_main),
                    self.generate_expression(expr.index, is_main),
                    is_main,
                )
        shape = self.thin_matrix_shape(inner)
        if shape is None:
            return None
        if shape[1] == 1:
            # The only row is the whole vector.
            return self.generate_expression(inner, is_main)
        return self._thin_component(
            inner, shape, self.generate_expression(expr.index, is_main), "0", is_main
        )

    def thin_matrix_member_expression(self, expr, is_main):
        """``m._m02`` and ``m._11_12`` of a one-row or one-column matrix, else ``None``."""
        elements = self.matrix_element_members(expr.member)
        if elements is None:
            return None
        shape = self.thin_matrix_shape(expr.object)
        if shape is None:
            return None
        rendered = self.postfix_operand(
            expr.object, self.generate_expression(expr.object, is_main)
        )
        _scalar, rows, columns = shape
        if rows == columns == 1:
            return rendered if len(elements) == 1 else None
        positions = [column if rows == 1 else row for row, column in elements]
        if max(positions) >= rows * columns:
            return None
        return f"{rendered}.{''.join('xyzw'[position] for position in positions)}"

    def thin_matrix_product_shape(self, args):
        """The shape of ``mul(column, row)``, the one product of thin matrices that is a matrix."""
        left, right = (self.thin_matrix_shape(arg) for arg in args)
        if left is None or right is None or left[2] != 1 or right[1] != 1:
            return None
        if left[1] < 2 or right[2] < 2:
            return None
        return left[0], left[1], right[2]
