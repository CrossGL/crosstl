"""The constants that a ``static_assert`` in a CUDA or HIP function names, written as their values.

CrossGL checks a ``static_assert`` while it translates. The importers write a ``constexpr int N = 3;`` of a function as
an ordinary local variable, whose value that check cannot use, so :func:`with_constant_values` writes
``static_assert(N > 1, "...")`` as ``static_assert(3 > 1, "...")``.
"""

from __future__ import annotations

import copy

from ..common_ast import ASTNode, FunctionCallNode

__all__ = ["with_constant_values"]

# The operand of these is a type or an object, not its value.
_UNEVALUATED = frozenset({"sizeof", "alignof", "decltype", "typeid", "noexcept"})
_NO_EXPRESSIONS = frozenset({"name", "op", "operator", "member", "target_type"})


def with_constant_values(call, constants):
    """``call`` with the names of the integral ``constants`` in its condition replaced when it is a ``static_assert``."""
    if call.name != "static_assert" or not call.args:
        return call
    call = copy.copy(call)
    call.args = [_with_values(call.args[0], constants), *call.args[1:]]
    return call


def _with_values(node, constants):
    if isinstance(node, str):
        known = constants.lookup(node)
        return node if known is None else str(known[0])
    if isinstance(node, list):
        return [_with_values(item, constants) for item in node]
    if not isinstance(node, ASTNode) or (
        isinstance(node, FunctionCallNode) and node.name in _UNEVALUATED
    ):
        return node
    if type(node).__name__ in ("MemberAccessNode", "LambdaNode"):
        return node
    node = copy.copy(node)
    for field, value in vars(node).items():
        if field not in _NO_EXPRESSIONS and isinstance(value, (str, list, ASTNode)):
            setattr(node, field, _with_values(value, constants))
    return node
