"""Variables that HLSL declares in a condition: ``if (int hit = trace()) ...``.

CrossGL has no such condition. :func:`declared_condition_statement` declares the variable in a block around the ``if`` or
``switch``, so the ``else`` branch can read it as well. A ``while`` loop declares and tests it at the top of each turn,
where a ``continue`` arrives too.
"""

from __future__ import annotations

import copy

from ..common_ast import BreakNode, SwitchNode, UnaryOpNode, WhileNode
from .DirectxAst import IfNode, ScopedBlockNode, VariableNode

__all__ = ["declared_condition_statement", "declares_condition"]


def declares_condition(statement) -> bool:
    """Whether the ``if``, ``switch`` or ``while`` ``statement`` declares a variable in its condition."""
    if not isinstance(statement, (IfNode, SwitchNode, WhileNode)):
        return False
    condition = _condition(statement)
    return (
        isinstance(condition, VariableNode)
        and bool(condition.vtype)
        and condition.value is not None
    )


def _condition_field(statement):
    return "expression" if isinstance(statement, SwitchNode) else "condition"


def _condition(statement):
    return getattr(statement, _condition_field(statement), None)


def declared_condition_statement(statement):
    """The block or loop that stands for ``statement``, whose condition declares a variable."""
    declaration = _condition(statement)
    value = VariableNode("", declaration.name)
    if isinstance(statement, WhileNode):
        leave = IfNode(UnaryOpNode("!", value), [BreakNode()], None)
        loop = copy.copy(statement)
        loop.condition = "true"
        loop.body = [declaration, leave, *(statement.body or [])]
        return loop
    tested = copy.copy(statement)
    setattr(tested, _condition_field(statement), value)
    return ScopedBlockNode([declaration, tested])
