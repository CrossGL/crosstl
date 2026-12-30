"""Intrinsics that store two results, written as two assignments.

HLSL's and Slang's ``sincos(x, s, c)`` and ``asuint(d, low, high)`` read their operand once and then store both results.
As two assignments the operand is read twice, which matters where the first store or the operand itself changes what the
second one reads: ``sincos(x, x, c)``, ``sincos(next(), s, c)``. The second result is then stored first, or the operand
is kept in a variable.
"""

from __future__ import annotations

from .common_ast import (
    ArrayAccessNode,
    AssignmentNode,
    ASTNode,
    CallNode,
    FunctionCallNode,
    MemberAccessNode,
    MethodCallNode,
    PostfixOpNode,
    UnaryOpNode,
    VariableNode,
)

__all__ = ["store_both_results"]

_OPERAND = "cgl_operand"
_PURE_UNARY = frozenset({"+", "-", "!", "~"})


def store_both_results(indent, operand, kind, stores, functions):
    """The statements that store two results of ``operand``.

    ``operand`` is a pair of its node and its text and ``kind`` its CrossGL type, or ``None`` where it is unknown;
    ``stores`` holds the target node, the target's text and a function from the operand's text to the result, for each
    result; ``functions`` names the functions of the program, whose calls can have effects.
    """
    node, text = operand
    names, effects = _reads(node, functions)
    order = list(stores)
    hidden = [_base_name(target) in names for target, _text, _result in stores]
    if (effects or all(hidden)) and kind is not None:
        lines = ["{", f"    {kind} {_OPERAND} = {text};"]
        lines += [
            f"    {target} = {result(_OPERAND)};" for _node, target, result in order
        ]
        lines.append("}")
    else:
        if hidden[0]:
            order.reverse()
        lines = [f"{target} = {result(text)};" for _node, target, result in order]
    return "".join(f"{indent}{line}\n" for line in lines)


def _base_name(target):
    while isinstance(target, (MemberAccessNode, ArrayAccessNode)):
        target = target.array if isinstance(target, ArrayAccessNode) else target.object
    return target.name if isinstance(target, VariableNode) else target


def _reads(node, functions):
    """The names that ``node`` reads, and whether evaluating it can change something."""
    names, effects, pending = set(), False, [node]
    while pending:
        item = pending.pop()
        if isinstance(item, (list, tuple)):
            pending.extend(item)
            continue
        if isinstance(item, str):
            # The HLSL reader keeps the names of resources in array accesses as text.
            names.add(item)
        if not isinstance(item, ASTNode):
            continue
        if isinstance(item, VariableNode):
            names.add(item.name)
        effects = effects or (
            isinstance(item, (AssignmentNode, CallNode, MethodCallNode, PostfixOpNode))
            or (isinstance(item, UnaryOpNode) and item.op not in _PURE_UNARY)
            or (isinstance(item, FunctionCallNode) and str(item.name) in functions)
        )
        pending.extend(vars(item).values())
    return names, effects
