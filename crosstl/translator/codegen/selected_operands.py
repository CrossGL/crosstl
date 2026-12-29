"""Operands that choose a value, ``uchar x = (c ? 1 : v) / 3``.

The HLSL and Slang generators hand the type that a value is stored in down to its operands, for literals and
constructors. A conditional expression converts its arms to that type. This is right where the chosen value is stored,
and wrong where the program computes with it first: -1000 / 3 is not uchar(-1000) / 3.
"""

from __future__ import annotations

from ..ast import BinaryOpNode, TernaryOpNode, UnaryOpNode

__all__ = ["computes_with_selection"]


def computes_with_selection(expression) -> bool:
    """Whether an operand of the binary ``expression``, or of an operator inside it, is a conditional expression."""
    pending = [expression.left, expression.right]
    while pending:
        node = pending.pop()
        if isinstance(node, TernaryOpNode):
            return True
        if isinstance(node, BinaryOpNode):
            pending += [node.left, node.right]
        elif isinstance(node, UnaryOpNode):
            pending.append(node.operand)
    return False
