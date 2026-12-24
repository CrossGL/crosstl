"""Integer constant expressions folded from the values of their parts, with C's truncating division."""

from __future__ import annotations

from ..ast import BinaryOpNode, LiteralNode, UnaryOpNode

__all__ = ["folded_integer", "is_literal_arithmetic"]


def _divide(left, right):
    quotient = abs(left) // abs(right)
    return quotient if (left < 0) == (right < 0) else -quotient


_BINARY = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": _divide,
    "%": lambda a, b: a - b * _divide(a, b),
    "<<": lambda a, b: a << b,
    ">>": lambda a, b: a >> b,
    "&": lambda a, b: a & b,
    "|": lambda a, b: a | b,
    "^": lambda a, b: a ^ b,
}


def folded_integer(expr, value_of):
    """The value of the unary or binary ``expr`` whose parts have the values ``value_of(part)``, else ``None``.

    A result outside the 32-bit signed range is not folded, because its value depends on the operand types.
    """
    if isinstance(expr, UnaryOpNode):
        operand = value_of(expr.operand)
        if operand is None or expr.operator not in {"-", "+"}:
            return None
        value = -operand if expr.operator == "-" else operand
    else:
        left, right = value_of(expr.left), value_of(expr.right)
        operation = _BINARY.get(expr.operator)
        if left is None or right is None or operation is None:
            return None
        if expr.operator in {"/", "%"} and right == 0:
            return None
        if expr.operator in {"<<", ">>"} and not 0 <= right < 32:
            return None
        value = operation(left, right)
    return value if -(2**31) <= value < 2**31 else None


def is_literal_arithmetic(expr):
    """Whether ``expr`` is arithmetic on integer literals alone, which WGSL reads as an abstract integer."""

    def is_literal(node):
        if isinstance(node, UnaryOpNode):
            return is_literal(node.operand)
        if isinstance(node, BinaryOpNode):
            return is_literal(node.left) and is_literal(node.right)
        return (
            isinstance(node, LiteralNode)
            and isinstance(node.value, int)
            and not isinstance(node.value, bool)
        )

    operand = expr.operand if isinstance(expr, UnaryOpNode) else expr
    return isinstance(operand, (BinaryOpNode, UnaryOpNode)) and is_literal(operand)
