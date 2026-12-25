"""The types of matrix expressions in CUDA and HIP output.

A bit cast or a component read of ``determinant(m)`` or ``m * v`` needs the type of the call or of the product. The
rules are those of GLSL 4.60, sections 5.9 (matrix operators) and 8.6 (matrix functions).
"""

from __future__ import annotations

from ..ast import BinaryOpNode, FunctionCallNode
from .cuda_matrix_helpers import MATRIX_FUNCTION_NAMES
from .cuda_subscripts import matrix_shape
from .pointer_device_memory import pointer_device_memory_type

__all__ = ["matrix_expression_type"]

_ARITHMETIC = frozenset({"+", "-", "*", "/"})


def matrix_expression_type(generator, node):
    """The CrossGL type of ``node`` when an operand is a matrix or it calls a matrix function, else ``None``.

    A read of device memory at an address has the type its function names.
    """
    if isinstance(node, BinaryOpNode):
        if node.operator not in _ARITHMETIC:
            return None
        left = _shape(generator, node.left)
        right = _shape(generator, node.right)
        return _operator_type(generator, node, left, right)
    if not isinstance(node, FunctionCallNode):
        return None
    name = getattr(node.function, "name", node.function)
    if not isinstance(name, str):
        return None
    if matrix_shape(name) is not None:
        return name
    device_type = pointer_device_memory_type(name)
    if device_type is not None:
        return device_type
    if name not in MATRIX_FUNCTION_NAMES or generator.is_user_defined_function(name):
        return None
    if name == "outerProduct":
        return _outer_product_type(generator, node.arguments)
    shape = _shape(generator, node.arguments[0]) if node.arguments else None
    if shape is None:
        return None
    scalar, columns, rows = shape
    if name == "determinant":
        return scalar
    if name == "transpose":
        columns, rows = rows, columns
    return _matrix(scalar, columns, rows)


def _operator_type(generator, node, left, right):
    if left is None and right is None:
        return None
    scalar = "double" if "double" in {(left or right)[0], (right or left)[0]} else None
    scalar = scalar or (left or right)[0]
    if left is not None and right is not None:
        if node.operator != "*":
            return _matrix(scalar, *left[1:])
        return _matrix(scalar, right[1], left[2])
    other = node.right if right is None else node.left
    if generator.vector_type_info(generator.expression_result_type(other)) is None:
        return _matrix(scalar, *(left or right)[1:])
    # The product of a matrix and a column, or of a row and a matrix.
    size = left[2] if left is not None else right[1]
    return f"{'d' if scalar == 'double' else ''}vec{size}"


def _outer_product_type(generator, arguments):
    vectors = [
        generator.vector_type_info(generator.expression_result_type(argument))
        for argument in arguments
    ]
    if len(vectors) != 2 or None in vectors:
        return None
    column, row = vectors
    scalar = "double" if column["component_type"] == "double" else "float"
    return _matrix(scalar, len(row["components"]), len(column["components"]))


def _shape(generator, node):
    type_name = generator.expression_result_type(node)
    if type_name is not None and not isinstance(type_name, str):
        type_name = generator.convert_type_node_to_string(type_name)
    return matrix_shape(type_name)


def _matrix(scalar, columns, rows):
    return f"{'d' if scalar == 'double' else ''}mat{columns}x{rows}"
