"""Functions of CUDA and HIP programs that return a reference to one of several objects.

``float& larger(float& a, float& b) { return a > b ? a : b; }`` names the object that a condition chooses, so
``larger(x, y) += 1`` writes ``x`` or ``y`` ([expr.cond]/4: the conditional of two lvalues is an lvalue).
:func:`chosen_value` reads such a function, also one written with ``if``, as the one expression it returns.
"""

from __future__ import annotations

from ..common_ast import (
    ArrayAccessNode,
    IfNode,
    MemberAccessNode,
    ReturnNode,
    TernaryOpNode,
)

__all__ = ["chosen_value", "is_place"]


def chosen_value(body):
    """What ``body`` returns, ``c ? a : b`` for ``if (c) return a; return b;``, or ``None`` when it does more."""
    statements = _statements(body)
    if not statements:
        return None
    first, rest = statements[0], statements[1:]
    if isinstance(first, ReturnNode):
        return first.value
    if isinstance(first, list):
        return chosen_value([*first, *rest])
    if not isinstance(first, IfNode) or first.if_constexpr:
        return None
    chain = [*(first.if_chain or [(first.condition, first.if_body)])]
    value = chosen_value([*_statements(first.else_body), *rest])
    for condition, branch in reversed([*chain, *(first.else_if_chain or [])]):
        taken = chosen_value([*_statements(branch), *rest])
        if taken is None or value is None:
            return None
        value = TernaryOpNode(condition, taken, value)
    return value


def _statements(body):
    return body if isinstance(body, list) else [] if body is None else [body]


def is_place(node):
    """Whether ``node`` names an object: a variable, a part of one, or a choice of two objects."""
    if isinstance(node, TernaryOpNode):
        return is_place(node.true_expr) and is_place(node.false_expr)
    if isinstance(node, MemberAccessNode):
        return node.is_pointer or is_place(node.object)
    if isinstance(node, ArrayAccessNode):
        return is_place(node.array)
    return isinstance(node, str)
