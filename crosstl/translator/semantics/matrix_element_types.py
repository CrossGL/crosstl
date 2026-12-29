"""One element type for both operands of a matrix operator, for Metal output.

Metal's operators on matrices are templates over one element type. ``m * h`` with a ``half`` and ``m * v`` with an
``int3`` or a ``half3`` are refused for a ``float3x3 m``, although each of them works on vectors. HLSL, Slang and GLSL
convert the operands, and :func:`share_matrix_element_types` writes their conversion out: to ``float`` if one operand
is ``float``, else to the ``half`` of the matrix. A literal takes the type of the matrix, except in GLSL, where ``2.0``
is a ``float``. The generator converts an integer scalar itself.

A ``half3x3`` that becomes a ``float3x3`` in an initializer, an assignment, a ``return`` or an argument needs its
conversion written as well.
"""

from __future__ import annotations

import copy
import re

from .. import ast as A
from .half_matrices import float_matrix, matrix_shape
from .hub_types import call_name, iter_functions
from .rewrite import call, is_pure
from .scoped_walk import ScopedWalker, parameter_type

__all__ = ["share_matrix_element_types"]

_OPERATORS = frozenset({"+", "-", "*", "/"})
_COMPONENTWISE = "matrixCompMult"
_GLSL = frozenset({"glsl", "opengl", "gles", "essl", "webgl"})
_SCALARS = {32: "float", 16: "float16_t"}
_PREFIXES = {32: "", 16: "f16"}
_FLOAT_MATRIX = re.compile(r"mat([234])(?:x([234]))?")


def share_matrix_element_types(program, target, source=None) -> None:
    """Convert the operands of ``program``'s matrix operators to one element type if ``target`` is Metal."""
    if str(target or "").lower() == "metal" and isinstance(program, A.ShaderNode):
        literals_adapt = str(source or "").lower() not in _GLSL
        _MatrixElements(program, literals_adapt).run_program()


class _MatrixElements(ScopedWalker):
    def __init__(self, program, literals_adapt):
        super().__init__(program)
        self.literals_adapt = literals_adapt
        self.result = None
        named = {}
        for function in iter_functions(program):
            named.setdefault(function.name, []).append(function.parameters or [])
        self.parameters = {
            name: found[0] for name, found in named.items() if len(found) == 1
        }

    def run(self, function, stage):
        self.result = function.return_type
        super().run(function, stage)

    def visit_declaration(self, node):
        node.initial_value = self._stored(node.initial_value, node.var_type)

    def visit(self, node):
        if isinstance(node, A.BinaryOpNode) and node.op in _OPERATORS:
            node.left, node.right = self._shared(node.left, node.right)
        elif isinstance(node, A.TernaryOpNode):
            node.true_expr, node.false_expr = self._shared(
                node.true_expr, node.false_expr
            )
        elif isinstance(node, A.FunctionCallNode):
            name = call_name(node)
            if name in self.parameters:
                for index, parameter in enumerate(self.parameters[name]):
                    if index < len(node.arguments):
                        node.arguments[index] = self._stored(
                            node.arguments[index], parameter_type(parameter)
                        )
            elif name == _COMPONENTWISE and len(node.arguments) == 2:
                node.arguments[:] = self._shared(*node.arguments)
        elif isinstance(node, A.ReturnNode):
            node.value = self._stored(node.value, self.result)
        elif isinstance(node, A.AssignmentNode):
            if node.operator[:-1] in _OPERATORS:
                self._update(node)
            elif node.operator == "=":
                wanted = self.scope.node_type(node.target)
                node.value = node.right = self._stored(node.value, wanted)

    def _stored(self, value, declared):
        """``value`` as the matrix that a variable, a parameter or a result of the ``declared`` type holds."""
        wanted = _matrix_type(declared)
        held = self._matrix(value) if wanted is not None and value is not None else None
        if held is None or held == wanted or held[1:] != wanted[1:]:
            return value
        return self._converted(value, wanted[0])

    def _update(self, node):
        """``m *= x``, computed in the wider type if ``x`` has it: ``m = f16mat3(mat3(m) * x)``."""
        bits = self._operand_bits(node.target)
        shared = self._shared_bits(node.target, node.value)
        if shared is None:
            return
        if shared == bits or not is_pure(node.target):
            node.value = node.right = self._converted(node.value, bits)
            return
        place = copy.deepcopy(node.target)
        value = A.BinaryOpNode(
            self._converted(place, shared),
            node.operator[:-1],
            self._converted(node.value, shared),
        )
        shape = self._matrix(node.target)
        lanes = 1 if shape else self.scope.infer(node.target).lanes
        node.operator = "="
        node.value = node.right = call(_type_name(bits, shape, lanes), [value])

    def _shared(self, left, right):
        """Both operands of an operator, converted where one of them is a matrix of another element type."""
        bits = self._shared_bits(left, right)
        if bits is None:
            return left, right
        return self._converted(left, bits), self._converted(right, bits)

    def _shared_bits(self, left, right):
        """The width of the type that an operator with a matrix computes in; ``None`` for all other operators."""
        matrices = [m[0] for m in map(self._matrix, (left, right)) if m is not None]
        if not matrices:
            return None
        widths = [self._operand_bits(left), self._operand_bits(right)]
        if None in widths:
            return None
        if self.literals_adapt and any(map(_is_literal, (left, right))):
            return matrices[0]
        return max(*widths, *matrices)

    def _operand_bits(self, node):
        """The width of the floating-point type of an operand, 0 for whole numbers and ``None`` for what stays as is."""
        matrix = self._matrix(node)
        if matrix is not None:
            return matrix[0]
        value = self.scope.infer(node)
        if value is None:
            return None
        if value.kind == "f":
            return value.bits if value.bits in _SCALARS else None
        return 0 if value.lanes > 1 or value.kind == "b" else None

    def _converted(self, node, bits):
        matrix = self._matrix(node)
        if matrix is not None:
            if matrix[0] == bits:
                return node
            return call(_type_name(bits, matrix, 1), [node])
        value = self.scope.infer(node)
        if (value.kind, value.bits) == ("f", bits):
            return node
        return call(_type_name(bits, None, value.lanes), [node])

    def _matrix(self, node):
        """``(bits, columns, rows)`` of an expression that is known to be a ``float`` or ``half`` matrix, or ``None``."""
        if isinstance(node, A.FunctionCallNode):
            name = call_name(node)
            if name in self.scope.functions:
                return _matrix_type(self.scope.functions[name])
            if name == "transpose" and node.arguments:
                operand = self._matrix(node.arguments[0])
                return operand and (operand[0], operand[2], operand[1])
            if name in {_COMPONENTWISE, "inverse"} and node.arguments:
                return self._matrix(node.arguments[0])
            return _matrix_type(A.NamedType(name)) if name else None
        if isinstance(node, A.BinaryOpNode):
            return self._matrix_result(node)
        if isinstance(node, A.UnaryOpNode):
            return self._matrix(node.operand) if node.op in {"+", "-"} else None
        if isinstance(node, A.TernaryOpNode):
            return self._matrix(node.true_expr) and self._matrix(node.false_expr)
        return _matrix_type(self.scope.node_type(node))

    def _matrix_result(self, node):
        if node.op not in _OPERATORS:
            return None
        left, right = self._matrix(node.left), self._matrix(node.right)
        if node.op != "*":
            return left or right
        if left and right:
            return left[0], right[1], left[2]
        # A matrix times a vector is a vector.
        other = self.scope.infer(node.right if left else node.left)
        return (left or right) if other is not None and other.lanes == 1 else None


def _is_literal(node):
    while isinstance(node, A.UnaryOpNode) and node.op in {"+", "-"}:
        node = node.operand
    return isinstance(node, A.LiteralNode)


def _type_name(bits, matrix, lanes):
    if matrix:
        return f"{_PREFIXES[bits]}mat{matrix[1]}x{matrix[2]}"
    return f"{_PREFIXES[bits]}vec{lanes}" if lanes > 1 else _SCALARS[bits]


def _matrix_type(node):
    shape = matrix_shape(node)
    if shape is not None:
        return 16, *shape
    found = float_matrix(node)
    if found is not None:
        return (32, *found[1]) if found[0] == "float" else None
    named = _FLOAT_MATRIX.fullmatch(
        str(node if isinstance(node, str) else getattr(node, "name", "") or "")
    )
    if named is None:
        return None
    return 32, int(named[1]), int(named[2] or named[1])
