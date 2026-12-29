"""Conversions between Rust integers of different widths and signs.

rust-gpu extends an integer by the signedness of the type it converts to: ``250u8 as i32`` is -6 there, and
``-3i8 as u32`` is 253. Rust extends by the type it converts from. A conversion that changes both is therefore written in
two steps, ``(x as u32) as i32``, each of which rust-gpu computes as Rust does.
"""

from __future__ import annotations

from ..ast import BinaryOpNode, LiteralNode, UnaryOpNode

_WIDTHS = {
    f"{sign}{size}": width
    for sign in "iu"
    for size, width in (("8", 8), ("16", 16), ("32", 32), ("64", 64), ("size", 32))
}


def _untyped_arithmetic(expr):
    """Could rustc infer the type of this expression entirely from the cast?"""
    if isinstance(expr, BinaryOpNode):
        return _untyped_arithmetic(expr.left) and _untyped_arithmetic(expr.right)
    if isinstance(expr, UnaryOpNode):
        return _untyped_arithmetic(expr.operand)
    if isinstance(expr, LiteralNode):
        expr = expr.value
    return type(expr) is int and -(2**31) <= expr < 2**31


def integer_cast(text, source, target, expr=None):
    """``text``, an operand of the scalar type ``source``, converted to ``target``."""
    if (
        source == "i32"
        and target in _WIDTHS
        and target.startswith("u")
        and (
            isinstance(expr, BinaryOpNode)
            or isinstance(expr, UnaryOpNode)
            and isinstance(expr.operand, (UnaryOpNode, BinaryOpNode))
        )
        and _untyped_arithmetic(expr)
    ):
        # Without this boundary rustc can infer u32 even for the operands
        # of -(3 + 7) or !(-7), neither of which can negate a u32.
        text = f"({text} as i32)"
    if source == "f16" and target in _WIDTHS:
        # rust-gpu implements Rust's saturating float-to-integer casts only for
        # f32 and f64. Widening a half to f32 is exact, even for subnormals.
        return f"(({text} as f32) as {target})"
    if (
        source in _WIDTHS
        and target in _WIDTHS
        and source[0] != target[0]
        and _WIDTHS[source] < _WIDTHS[target]
    ):
        return f"(({text} as {source[0]}{_WIDTHS[target]}) as {target})"
    return f"({text} as {target})"
