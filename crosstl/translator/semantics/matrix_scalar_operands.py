"""Integer scalars combined with a matrix, converted to the matrix's component type.

HLSL and desktop GLSL convert an integer scalar that a matrix is added to, subtracted from, multiplied or divided by:
``m * 2``, ``m += i``, ``1 - m``. GLSL ES, WGSL and Rust convert nothing. :func:`convert_matrix_scalar_operands` writes
the conversion out for them: ``m * 2.0``, ``m += float(i)``. GLSL and GLSL ES output share a target name here, so
desktop GLSL output has the conversion too. Metal converts no operand of a matrix, not even a ``half``:
:mod:`.matrix_element_types` handles it.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name
from .memory_places import literal_int
from .rewrite import call
from .scoped_walk import ScopedWalker

__all__ = ["convert_matrix_scalar_operands"]

_TARGETS = frozenset({"opengl", "glsl", "gles", "essl", "webgl", "wgsl", "rust"})
_OPERATORS = frozenset({"+", "-", "*", "/"})
_FLOAT_MATRICES = frozenset(
    f"mat{size}"
    for size in ("2", "3", "4", *(f"{c}x{r}" for c in range(2, 5) for r in range(2, 5)))
)


def convert_matrix_scalar_operands(program, target) -> None:
    """Convert the integer scalars that ``program`` combines with binary32 matrices for ``target``."""
    if str(target or "").lower() in _TARGETS and isinstance(program, A.ShaderNode):
        _MatrixScalars(program).run_program()


class _MatrixScalars(ScopedWalker):
    def visit(self, node):
        if isinstance(node, A.BinaryOpNode) and node.op in _OPERATORS:
            if self._is_matrix(node.left):
                node.right = self._converted(node.right)
            elif self._is_matrix(node.right):
                node.left = self._converted(node.left)
        elif (
            isinstance(node, A.AssignmentNode)
            and node.operator[:-1] in _OPERATORS
            and self._is_matrix(node.target)
        ):
            node.value = node.right = self._converted(node.value)

    def _converted(self, operand):
        value = self.scope.infer(operand)
        if value is None or value.lanes != 1 or value.kind not in "iu":
            return operand
        literal = literal_int(operand)
        if literal is not None:
            return A.LiteralNode(float(literal), A.PrimitiveType("float"))
        return call("float", [operand])

    def _is_matrix(self, node):
        """Whether ``node`` is known to be a matrix of ``float``."""
        if isinstance(node, A.FunctionCallNode):
            name = call_name(node)
            if name == "transpose" and name not in self.scope.functions:
                return bool(node.arguments) and self._is_matrix(node.arguments[0])
            if name in self.scope.functions:
                return _is_float_matrix(self.scope.functions[name])
            return name in _FLOAT_MATRICES
        if isinstance(node, A.BinaryOpNode):
            left, right = self._is_matrix(node.left), self._is_matrix(node.right)
            if node.op == "*":
                # A matrix times a vector is a vector.
                other = self.scope.infer(node.right if left else node.left)
                scaled = other is not None and other.lanes == 1
                return (left and right) or ((left or right) and scaled)
            return node.op in _OPERATORS and (left or right)
        if isinstance(node, A.UnaryOpNode):
            return node.op in "+-" and self._is_matrix(node.operand)
        if isinstance(node, A.TernaryOpNode):
            return self._is_matrix(node.true_expr) and self._is_matrix(node.false_expr)
        return _is_float_matrix(self.scope.node_type(node))


def _is_float_matrix(type_node):
    if isinstance(type_node, A.MatrixType):
        return getattr(type_node.element_type, "name", None) == "float"
    name = type_node if isinstance(type_node, str) else getattr(type_node, "name", None)
    return name in _FLOAT_MATRICES
