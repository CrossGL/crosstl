"""Values of WGSL constant expressions made of untyped integer literals.

WGSL gives ``1 - 2`` the type AbstractInt and evaluates it before any conversion, so ``u32(1 - 2)`` converts the
value -1, which ``u32`` cannot represent, and the shader is rejected (WGSL, "Abstract Numeric Types"). CrossGL and the
C-style languages give it the type ``int``, whose conversion to ``uint`` keeps the bits. The WGSL generator uses the
values to tell when a conversion has to go through ``i32``.
"""

from __future__ import annotations

from ..ast import BinaryOpNode, LiteralNode, TernaryOpNode, UnaryOpNode

__all__ = ["is_negative_abstract_integer"]

_I32_MIN = -(1 << 31)
_I32_MAX = (1 << 31) - 1
# Conditionals multiply the possible values. Larger sets do not occur in real shaders and are not worth following.
_MAX_VALUES = 64


def _quotient(left, right):
    """Integer division truncated toward zero, as in WGSL and C."""
    quotient = abs(left) // abs(right)
    return quotient if (left < 0) == (right < 0) else -quotient


_UNARY = {"+": lambda x: x, "-": lambda x: -x, "~": lambda x: ~x}
_BINARY = {
    "+": lambda x, y: x + y,
    "-": lambda x, y: x - y,
    "*": lambda x, y: x * y,
    "/": _quotient,
    "%": lambda x, y: x - y * _quotient(x, y),
    "&": lambda x, y: x & y,
    "|": lambda x, y: x | y,
    "^": lambda x, y: x ^ y,
    "<<": lambda x, y: x << y,
    ">>": lambda x, y: x >> y,
}


def _literal_values(expr):
    value = expr.value
    if not isinstance(value, int) or isinstance(value, bool):
        return None
    literal_type = expr.literal_type
    type_name = str(getattr(literal_type, "name", literal_type))
    return {value} if literal_type is None or type_name in {"int", "i32"} else None


def _binary_values(expr):
    apply = _BINARY.get(expr.operator)
    left = _possible_values(expr.left) if apply is not None else None
    right = _possible_values(expr.right) if left is not None else None
    if right is None or len(left) * len(right) > _MAX_VALUES:
        return None
    if expr.operator in {"/", "%"} and 0 in right:
        return None
    if expr.operator in {"<<", ">>"} and not all(0 <= y < 32 for y in right):
        return None
    return {apply(x, y) for x in left for y in right}


def _possible_values(expr):
    """The values ``expr`` can have if it is made of untyped integer literals, else ``None``.

    A conditional has the values of both branches: whether its condition is a constant, and which one, does not
    matter for a conversion that is valid either way.
    """
    if isinstance(expr, LiteralNode):
        return _literal_values(expr)
    if isinstance(expr, UnaryOpNode):
        apply = None if expr.is_postfix else _UNARY.get(expr.operator)
        values = _possible_values(expr.operand) if apply is not None else None
        return None if values is None else {apply(x) for x in values}
    if isinstance(expr, BinaryOpNode):
        return _binary_values(expr)
    if isinstance(expr, TernaryOpNode):
        true_values = _possible_values(expr.true_expr)
        false_values = _possible_values(expr.false_expr)
        if true_values is None or false_values is None:
            return None
        values = true_values | false_values
        return values if len(values) <= _MAX_VALUES else None
    return None


def is_negative_abstract_integer(expr):
    """Whether ``expr`` is made of untyped integer literals, can be negative, and always fits ``i32``.

    A value outside ``i32``, as in ``2147483647 + 1``, is left alone: ``u32`` may represent it, and ``i32`` does not.
    """
    values = _possible_values(expr)
    return (
        values is not None
        and min(values) < 0
        and all(_I32_MIN <= value <= _I32_MAX for value in values)
    )
