"""Integer constant expressions folded from the values of their parts, with C's truncating division."""

from __future__ import annotations

from ..ast import BinaryOpNode, FunctionCallNode, LiteralNode, UnaryOpNode

__all__ = ["folded_integer", "is_literal_arithmetic", "is_literal_integer_call"]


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


# The functions of integers whose result for abstract integers WGSL computes as an abstract integer.
_ABSTRACT_FUNCTIONS = frozenset({"abs", "clamp", "max", "min", "sign"})


def _is_literal_integer(node):
    """Whether ``node`` holds integer literals, operators and :data:`_ABSTRACT_FUNCTIONS` alone."""
    if isinstance(node, UnaryOpNode):
        return _is_literal_integer(node.operand)
    if isinstance(node, BinaryOpNode):
        return _is_literal_integer(node.left) and _is_literal_integer(node.right)
    if is_literal_integer_call(node):
        return True
    return (
        isinstance(node, LiteralNode)
        and isinstance(node.value, int)
        and not isinstance(node.value, bool)
    )


def is_literal_integer_call(expr):
    """Whether ``expr`` is a call such as ``min(-1, 12)``, which WGSL reads as an abstract integer."""
    return (
        isinstance(expr, FunctionCallNode)
        and getattr(expr.function, "name", None) in _ABSTRACT_FUNCTIONS
        and all(map(_is_literal_integer, expr.arguments))
    )


def is_literal_arithmetic(expr):
    """Whether ``expr`` is arithmetic on integer literals alone, which WGSL reads as an abstract integer."""
    operand = expr.operand if isinstance(expr, UnaryOpNode) else expr
    return isinstance(operand, (BinaryOpNode, UnaryOpNode)) and _is_literal_integer(
        operand
    )
