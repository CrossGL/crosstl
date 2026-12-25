"""``double`` arithmetic whose result ``float`` arithmetic gives exactly, for targets without a ``double`` type.

HLSL's ``0.5L`` and GLSL's ``0.5lf`` make ``x * 0.5L`` a ``double`` operation although the shader reads and stores only
``float`` values. Metal, WGSL and GLSL ES have no ``double``. :func:`narrow_double_arithmetic` writes such an operation
in ``float`` where the two give the same value, and leaves every other one for the target to refuse:

- Arithmetic on constants is computed here in binary64, and its result rounded once.
- ``float(a op b)`` for one ``+``, ``-``, ``*`` or ``/`` of two binary32 values is the binary32 operation: binary64 has
  more than twice the digits of binary32 plus two, so rounding twice gives what rounding once gives.
- A comparison of a binary32 value with a constant between two binary32 values compares with one of these two.
- A binary32 value times or divided by a power of two is a binary32 value.
"""

from __future__ import annotations

import math
import struct as binary

from .. import ast as A
from .hub_types import FLOAT32, call_name, type_from_name, type_from_node
from .rewrite import child_slot_list, get_child, set_child
from .scoped_walk import ScopedWalker, parameter_type, program_stages

__all__ = ["narrow_double_arithmetic"]

_TARGETS = {"metal", "wgsl", "webgl"}
_ARITHMETIC = {"+", "-", "*", "/"}
_COMPARISONS = {"<", "<=", ">", ">=", "==", "!="}
_MIRRORED = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "==": "==", "!=": "!="}
_SMALLEST_NORMAL = 2.0**-126


def _is_float(value_type, bits) -> bool:
    return value_type is not None and value_type.kind == "f" and value_type.bits == bits


def _binary32(value):
    """The binary32 value nearest ``value``, or ``None`` where it is too large for one."""
    try:
        return binary.unpack("<f", binary.pack("<f", value))[0]
    except OverflowError:
        return None


def _neighbour(value, step):
    """The binary32 value next to the normal ``value``, above it for a ``step`` of 1 and below it for -1."""
    bits = binary.unpack("<I", binary.pack("<f", value))[0]
    return binary.unpack(
        "<f", binary.pack("<I", bits + (step if value > 0 else -step))
    )[0]


def _literal(value, type_name="float"):
    """The literal of a binary32 value, with the fewest digits that name it."""
    if type_name == "float":
        value = next(
            shorter
            for shorter in (float(f"{value:.{digits}g}") for digits in range(1, 18))
            if _binary32(shorter) == _binary32(value)
        )
    literal = A.LiteralNode(abs(value), A.PrimitiveType(type_name))
    return A.UnaryOpNode("-", literal) if math.copysign(1, value) < 0 else literal


def _is_power_of_two(value) -> bool:
    return (
        value != 0
        and abs(math.frexp(value)[0]) == 0.5
        and _SMALLEST_NORMAL <= abs(value) <= 1 / _SMALLEST_NORMAL
    )


class _Narrowing(ScopedWalker):
    def __init__(self, program):
        super().__init__(program)
        self.functions = {}
        for function in self.program_functions():
            self.functions.setdefault(function.name, []).append(function)
        self.return_type = None

    def program_functions(self):
        yield from getattr(self.program, "functions", None) or []
        for stage in program_stages(self.program):
            yield from getattr(stage, "local_functions", None) or []

    def run_program(self):
        declared = [
            *(getattr(self.program, "constants", None) or []),
            *(getattr(self.program, "global_variables", None) or []),
        ]
        for stage in program_stages(self.program):
            declared.extend(getattr(stage, "local_variables", None) or [])
        for variable in declared:
            for field, key in child_slot_list(variable):
                self._walk(get_child(variable, field, key))
            self.initializer(variable)
        super().run_program()

    def run(self, function, stage):
        self.return_type = getattr(function, "return_type", None)
        super().run(function, stage)

    def _walk(self, node):
        super()._walk(node)
        if isinstance(node, A.VariableNode):
            self.initializer(node)

    def initializer(self, variable):
        declared = getattr(variable, "const_type", None) or parameter_type(variable)
        for field in ("initial_value", "value"):
            self.convert(variable, getattr(variable, field, None), declared)

    def visit(self, node):
        if isinstance(node, A.BinaryOpNode):
            if node.op in _COMPARISONS:
                self.compare(node)
        elif isinstance(node, A.AssignmentNode):
            if node.operator == "=":
                self.convert(node, node.value, self.scope.infer(node.target))
            elif (
                node.operator[:-1] in _ARITHMETIC
                and _is_float(self.scope.infer(node.target), 32)
                and _is_float(self.scope.infer(node.value), 64)
            ):
                self.replace(node, node.value, self.exact(node.value))
        elif isinstance(node, A.ReturnNode):
            self.convert(node, node.value, self.return_type)
        elif isinstance(node, A.CastNode):
            self.convert(node, node.expression, node.target_type)
        elif isinstance(node, A.ConstructorNode):
            for argument in list(node.arguments or []):
                self.convert(node, argument, node.constructor_type)
        elif isinstance(node, A.FunctionCallNode):
            self.call(node)

    def call(self, node):
        name, arguments = call_name(node), list(node.arguments or [])
        overloads = self.functions.get(name)
        if overloads is None:
            constructed = type_from_name(name or "")
            for argument in arguments:
                self.convert(node, argument, constructed)
        elif len(overloads) == 1:
            for argument, parameter in zip(arguments, overloads[0].parameters or []):
                self.convert(node, argument, parameter_type(parameter))

    def convert(self, node, value, target):
        """Write the ``double`` that ``node`` converts to ``target``, a type or its node, without ``double``."""
        if isinstance(target, A.TypeNode):
            target = type_from_node(target)
        if (
            value is None
            or target is None
            or not _is_float(self.scope.infer(value), 64)
        ):
            return
        if target.kind == "f" and target.bits < 64:
            narrowed = self.rounded(value, target)
        elif target.kind in "iu":
            constant = self.constant(value)
            if constant is not None and abs(constant) < 2**31:
                narrowed = _literal(int(constant), "int")
            else:
                narrowed = self.exact(value)
        else:
            return
        self.replace(node, value, narrowed)

    def replace(self, node, old, new):
        if new is None:
            return
        for field, key in child_slot_list(node):
            if get_child(node, field, key) is old:
                set_child(node, field, key, new)
                return

    def constant(self, expr):
        """The binary64 value of a constant that a ``double`` operation reads, or ``None``."""
        if isinstance(expr, A.LiteralNode):
            value = expr.value
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return None
            if expr.get_annotation(A.FLOAT_LITERAL_SUFFIX) is not None:
                return _binary32(value)
            return (
                float(value) if abs(value) < 2**53 or isinstance(value, float) else None
            )
        if isinstance(expr, A.UnaryOpNode) and expr.op in ("+", "-"):
            value = self.constant(expr.operand)
            return -value if value is not None and expr.op == "-" else value
        if isinstance(expr, A.FunctionCallNode) and len(expr.arguments or []) == 1:
            name = call_name(expr)
            argument = expr.arguments[0]
            if name == "double":
                return self.constant(argument)
            if name in ("uintBitsToFloat", "intBitsToFloat"):
                bits = getattr(argument, "value", None)
                if isinstance(argument, A.LiteralNode) and type(bits) is int:
                    value = binary.unpack("<f", binary.pack("<I", bits & 0xFFFFFFFF))[0]
                    return value if math.isfinite(value) else None
            return None
        if (
            isinstance(expr, A.BinaryOpNode)
            and expr.op in _ARITHMETIC
            and _is_float(self.scope.infer(expr), 64)
        ):
            left, right = self.constant(expr.left), self.constant(expr.right)
            if left is None or right is None or expr.op == "/" and right == 0:
                return None
            value = {
                "+": lambda: left + right,
                "-": lambda: left - right,
                "*": lambda: left * right,
                "/": lambda: left / right,
            }[expr.op]()
            return value if math.isfinite(value) else None
        return None

    def exact(self, expr):
        """A ``float`` expression with the value of ``expr``, or ``None``."""
        constant = self.constant(expr)
        if constant is not None:
            return _literal(constant) if _binary32(constant) == constant else None
        if _is_float(self.scope.infer(expr), 32):
            return expr
        if isinstance(expr, A.UnaryOpNode) and expr.op in ("+", "-"):
            operand = self.exact(expr.operand)
            return None if operand is None else A.UnaryOpNode(expr.op, operand)
        if isinstance(expr, A.TernaryOpNode):
            arms = self.exact(expr.true_expr), self.exact(expr.false_expr)
            return None if None in arms else A.TernaryOpNode(expr.condition, *arms)
        if isinstance(expr, A.FunctionCallNode):
            widened = call_name(expr) == "double" and len(expr.arguments or []) == 1
            return self.exact(expr.arguments[0]) if widened else None
        if isinstance(expr, A.BinaryOpNode) and expr.op in ("*", "/"):
            scale = self.constant(expr.right)
            scaled = expr.left
            if scale is None and expr.op == "*":
                scale, scaled = self.constant(expr.left), expr.right
            if scale is not None and _is_power_of_two(scale):
                scaled = self.exact(scaled)
                if scaled is not None:
                    return A.BinaryOpNode(scaled, expr.op, _literal(scale))
        return None

    def rounded(self, expr, target=FLOAT32):
        """An expression of the type ``target`` with the value of ``expr`` rounded once to it, or ``None``."""
        constant = self.constant(expr)
        if constant is not None:
            if target.bits != 32:
                return A.LiteralNode(constant, A.PrimitiveType("float"))
            nearest = _binary32(constant)
            return None if nearest is None else _literal(nearest)
        if target.bits != 32:
            return None
        exact = self.exact(expr)
        if exact is not None:
            return exact
        if isinstance(expr, A.UnaryOpNode) and expr.op in ("+", "-"):
            operand = self.rounded(expr.operand)
            return None if operand is None else A.UnaryOpNode(expr.op, operand)
        if isinstance(expr, A.TernaryOpNode):
            arms = self.rounded(expr.true_expr), self.rounded(expr.false_expr)
            return None if None in arms else A.TernaryOpNode(expr.condition, *arms)
        if isinstance(expr, A.BinaryOpNode) and expr.op in _ARITHMETIC:
            left, right = self.exact(expr.left), self.exact(expr.right)
            if left is not None and right is not None:
                return A.BinaryOpNode(left, expr.op, right)
        return None

    def compare(self, node):
        if not any(
            _is_float(self.scope.infer(side), 64) for side in (node.left, node.right)
        ):
            return
        left, right = self.exact(node.left), self.exact(node.right)
        if left is None and right is not None:
            left = self.bound(node.left, _MIRRORED[node.op])
        elif right is None and left is not None:
            right = self.bound(node.right, node.op)
        if left is not None and right is not None:
            self.replace(node, node.left, left)
            self.replace(node, node.right, right)

    def bound(self, expr, op):
        """The binary32 constant ``b`` for which ``x op b`` is ``x op expr`` for every binary32 ``x``, or ``None``."""
        constant = self.constant(expr)
        if constant is None or op in ("==", "!="):
            return None
        nearest = _binary32(constant)
        if nearest is None or abs(nearest) <= _SMALLEST_NORMAL:
            return None
        above = op in ("<", ">=")
        if above != (nearest > constant):
            nearest = _neighbour(nearest, 1 if above else -1)
        return _literal(nearest) if math.isfinite(nearest) else None


def narrow_double_arithmetic(program, target):
    """Write ``double`` operations of ``program`` in ``float`` where ``target`` has no ``double`` and none differs."""
    if target in _TARGETS:
        _Narrowing(program).run_program()
