"""Slang's integer ``sign`` where only an integer gives the right value.

Slang's ``sign`` returns an ``int`` for every operand (Slang core module), and CrossGL's the type of its operand.
``sign(x) / 2`` of a ``float x`` divides integers and gives zero, and ``sign(x) & 1`` exists for integers only. An
integer made of such signs is converted, ``int(sign(x)) / 2``. Every other operator gives the same value for both types,
so its operands stay as they are.
"""

from ..common_ast import BinaryOpNode, FunctionCallNode, TernaryOpNode, UnaryOpNode
from .slang_value_casts import slang_value_shape

__all__ = ["SlangIntegerSigns"]

_INTEGER_ONLY = frozenset({"/", "%", "&", "|", "^", "<<", ">>"})
_ARITHMETIC = _INTEGER_ONLY | {"+", "-", "*"}


def _integer(count):
    return "int" if count == 1 else f"int{count}"


class SlangIntegerSigns:
    """The conversions of ``sign`` for the Slang importer, whose ``matrix_value_type`` types expressions."""

    def integer_sign_operands(self, node, left, right):
        """The operands of ``node`` with integers made of signs converted, ``None`` when there is no such operand."""
        if node.op not in _INTEGER_ONLY:
            return None
        lanes = [self._sign_lanes(node.left), self._sign_lanes(node.right)]
        if None in lanes or not any(lanes):
            return None
        operands = []
        for child, text, count, is_right in zip(
            (node.left, node.right), (left, right), lanes, (False, True)
        ):
            if count:
                text = f"{self.map_type(_integer(count))}({text})"
            elif self.binary_child_needs_parentheses(node.op, child, is_right):
                text = f"({text})"
            operands.append(text)
        return operands

    def integer_sign_type(self, value):
        """The Slang type of a variable that ``value``, an integer made of signs, initializes, else ``None``."""
        count = self._sign_lanes(value) if value is not None else None
        return _integer(count) if count else None

    def inferred_sign_value(self, node, text):
        """``text``, the value that ``node`` assigns, converted where it gives a ``let`` or ``var`` its type."""
        if getattr(node.left, "vtype", None) not in {"let", "var"}:
            return text
        kind = self.integer_sign_type(node.right)
        return text if kind is None else f"{self.map_type(kind)}({text})"

    def _sign_lanes(self, expr):
        """The components of an integer built from signs, 0 for another integer, ``None`` for anything else."""
        if isinstance(expr, UnaryOpNode) and expr.op in {"-", "+", "~"}:
            return self._sign_lanes(expr.operand)
        if isinstance(expr, BinaryOpNode) and expr.op in _ARITHMETIC:
            parts = [expr.left, expr.right]
        elif isinstance(expr, TernaryOpNode):
            parts = [expr.true_expr, expr.false_expr]
        else:
            return self._leaf_lanes(expr)
        lanes = [self._sign_lanes(part) for part in parts]
        return None if None in lanes else max(lanes)

    def _leaf_lanes(self, expr):
        known = self.matrix_value_type(expr)
        shape = slang_value_shape(known[0]) if known else None
        if (
            isinstance(expr, FunctionCallNode)
            and self.canonical_function_call_name(expr.name)[0] == "sign"
            and expr.name not in self.user_function_names
        ):
            operand = self.matrix_value_type(expr.args[0])
            shape = slang_value_shape(operand[0]) if operand else None
            return shape[1] if shape is not None else None
        if shape is None:
            return None
        return 0 if shape[0].startswith(("int", "uint")) else None
