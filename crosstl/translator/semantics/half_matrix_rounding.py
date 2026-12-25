"""Rounds half matrices for a target that holds them in ``float`` matrices and rounds scalars and vectors itself.

GLSL has no 16-bit matrix without extensions, so GLSL output declares ``half2x2`` as ``mat2``. The generator rounds
every ``half`` to ``half4`` it computes to a binary16 value. :func:`round_half_matrices` does the same for a
matrix, once per operation as MSL does:

- ``half2x2(a)``, ``m * n``, ``m + n`` and ``m * s`` become ``cgl_half_matrix2x2(...)``, a function that rounds each
  column;
- ``m * v`` and ``v * m`` become ``f16vec2(...)``, which the generator rounds.

``m * f`` with a ``float`` operand is a ``float`` operation and keeps its value. Targets that compute half values in
binary32 throughout use :mod:`.half` instead.
"""

from __future__ import annotations

import functools

from .. import ast as A
from .half import half_from_name
from .half_matrices import matrix_shape, result_shape
from .hub_types import call_name
from .rewrite import call, child_slots, clone, get_child, is_pure, set_child
from .scoped_walk import ScopedWalker

__all__ = ["round_half_matrices"]

_TARGETS = frozenset({"opengl", "glsl", "gles", "essl", "webgl"})
_MARK = "cgl_rounded_half_matrix"
_OPERATORS = frozenset({"+", "-", "*", "/"})


def round_half_matrices(program, target) -> None:
    """Round every half matrix ``program`` computes when ``target`` holds it in a ``float`` matrix."""
    if str(target or "").lower() in _TARGETS and isinstance(program, A.ShaderNode):
        rounder = _MatrixRounder(program)
        rounder.run_program()
        if rounder.shapes:
            program.functions = [
                *(clone(_helper(shape)) for shape in sorted(rounder.shapes)),
                *(program.functions or []),
            ]


def _spelling(shape) -> str:
    return f"f16mat{shape[0]}x{shape[1]}"


def _helper_name(shape) -> str:
    return f"cgl_half_matrix{shape[0]}x{shape[1]}"


@functools.lru_cache(maxsize=None)
def _helper(shape):
    """The function that rounds the columns of a ``float`` matrix of ``shape``, ``(columns, rows)``."""
    from ..source_registry import SOURCE_REGISTRY, register_default_sources

    register_default_sources()
    columns, rows = shape
    rounded = ", ".join(f"f16vec{rows}(value[{column}])" for column in range(columns))
    text = (
        f"shader __cgl_half_matrix {{ {_spelling(shape)} {_helper_name(shape)}(mat{columns}x{rows} value) "
        f"{{ return {_spelling(shape)}({rounded}); }} }}"
    )
    (function,) = SOURCE_REGISTRY.get("cgl").parse(text).functions
    return function


class _MatrixRounder(ScopedWalker):
    def __init__(self, program):
        super().__init__(program)
        self.shapes = set()
        self.return_shape = None

    def run(self, function, stage):
        self.return_shape = matrix_shape(getattr(function, "return_type", None))
        super().run(function, stage)

    def _walk(self, node):
        if not isinstance(node, A.VariableNode):
            super()._walk(node)
            return
        # The walker declares a variable instead of visiting it; its initializer is rewritten first.
        for field, key in list(child_slots(node)):
            self._walk(get_child(node, field, key))
        self.round_children(node)
        self.convert(node, "initial_value", matrix_shape(node.var_type))
        self.scope.declare(node.name, node.var_type)

    def round_children(self, node):
        for field, key in list(child_slots(node)):
            child = get_child(node, field, key)
            rounded = self.rounded(child)
            if rounded is not None:
                set_child(node, field, key, rounded)

    def visit(self, node):
        self.round_children(node)
        if isinstance(node, A.ReturnNode):
            self.convert(node, "value", self.return_shape)
        elif isinstance(node, A.AssignmentNode):
            self.visit_assignment(node)

    def visit_assignment(self, node):
        shape = self.shape(node.target)
        operator = str(node.operator)
        if shape is None:
            return
        if operator == "=":
            self.convert(node, "value", shape)
        elif operator[:-1] in _OPERATORS and is_pure(node.target):
            operation = A.BinaryOpNode(clone(node.target), operator[:-1], node.value)
            node.operator, node.value = "=", operation
            self.convert(node, "value", shape)

    def convert(self, node, field, shape):
        """Round the value a declaration, an assignment or a return converts to a half matrix of ``shape``."""
        value = getattr(node, field, None)
        if shape is None or not isinstance(value, A.ASTNode):
            return
        value = self.rounded(value) or value
        # A braced list is not a value of its own; its columns are rounded where they convert.
        if self.shape(value) is None and not isinstance(value, A.ArrayLiteralNode):
            value = self.round_matrix(value, shape)
        setattr(node, field, value)

    def shape(self, expr):
        """The ``(columns, rows)`` of an expression whose value is a half matrix, or ``None``."""
        if not isinstance(expr, A.ASTNode):
            return None
        if _MARK in expr.annotations:
            return expr.annotations[_MARK]
        if isinstance(expr, A.UnaryOpNode):
            if expr.op == "*":
                pointer = self.scope.node_type(expr.operand)
                return matrix_shape(getattr(pointer, "pointee_type", None))
            return self.shape(expr.operand) if expr.op in ("+", "-") else None
        if isinstance(expr, A.TernaryOpNode):
            return self.shape(expr.true_expr)
        if isinstance(expr, A.FunctionCallNode):
            name = call_name(expr)
            if name in self.scope.functions:
                return matrix_shape(self.scope.functions[name])
            if name == "transpose" and len(expr.arguments) == 1:
                shape = self.shape(expr.arguments[0])
                return shape and (shape[1], shape[0])
            return matrix_shape(str(name or ""))
        return matrix_shape(self.scope.node_type(expr))

    def operand(self, expr):
        """The shape of an operand of a half operation, or ``None`` when its type makes the operation another."""
        shape = self.shape(expr)
        if shape is not None:
            return shape
        if isinstance(expr, A.FunctionCallNode):
            half = half_from_name(call_name(expr))
            if half is not None:
                return half.lanes
        kind = self.scope.infer(expr)
        if kind is None or (kind.kind == "f" and kind.bits != 16):
            return None
        return kind.lanes

    def round_matrix(self, value, shape):
        self.shapes.add(shape)
        result = call(_helper_name(shape), [value])
        result.source_location = getattr(value, "source_location", None)
        result.annotations[_MARK] = shape
        return result

    def round_value(self, value, shape):
        if isinstance(shape, tuple):
            return self.round_matrix(value, shape)
        result = call(f"f16vec{shape}", [value])
        result.source_location = getattr(value, "source_location", None)
        return result

    def rounded(self, expr):
        """``expr`` rounded to binary16 when it computes with half matrices, else ``None``."""
        if not isinstance(expr, A.ASTNode) or _MARK in expr.annotations:
            return None
        if isinstance(expr, A.BinaryOpNode) and expr.op in _OPERATORS:
            if self.shape(expr.left) is None and self.shape(expr.right) is None:
                return None
            left, right = self.operand(expr.left), self.operand(expr.right)
            if left is None or right is None:
                return None
            # Division works on each element, as addition does.
            operator = "+" if expr.op == "/" else expr.op
            result = result_shape(operator, left, right)
            return None if result is None else self.round_value(expr, result)
        if not isinstance(expr, A.FunctionCallNode):
            return None
        name, arguments = call_name(expr), list(expr.arguments or [])
        if name in self.scope.functions:
            return None
        shape = matrix_shape(str(name or ""))
        if shape is not None:
            if all(self.operand(argument) is not None for argument in arguments):
                return None
            return self.round_matrix(expr, shape)
        if name in ("inverse", "matrixCompMult") and arguments:
            operand = self.shape(arguments[0])
            if operand is not None and operand == self.shape(arguments[-1]):
                return self.round_matrix(expr, operand)
        return None
