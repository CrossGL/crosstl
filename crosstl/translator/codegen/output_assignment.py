"""Whether a function assigns an output on every path before it reads or returns it.

GLSL, HLSL and MSL leave an output that a path does not assign undefined. Rust and Mojo refuse to read such a
variable, so their generators give the output a first value where :func:`is_assigned_first` finds a path without one.
"""

from __future__ import annotations

from .. import ast as A
from ..semantics.rewrite import iter_subtree_nodes

__all__ = ["is_assigned_first"]

_LEAVES = (A.ReturnNode, A.BreakNode, A.ContinueNode)


def _mentions(node, name):
    return any(
        isinstance(item, _LEAVES)
        or (isinstance(item, A.IdentifierNode) and item.name == name)
        for item in iter_subtree_nodes(node)
    )


def _assigns(statement, name):
    """Whether ``statement`` assigns all of ``name`` on each of its paths and does not read it before."""
    if isinstance(statement, A.ExpressionStatementNode):
        statement = statement.expression
    if isinstance(statement, A.AssignmentNode):
        return (
            statement.operator == "="
            and isinstance(statement.target, A.IdentifierNode)
            and statement.target.name == name
            and not _mentions(statement.value, name)
        )
    if isinstance(statement, A.BlockNode):
        return is_assigned_first(statement.statements, name)
    if isinstance(statement, A.IfNode):
        return (
            not _mentions(statement.condition, name)
            and statement.else_branch is not None
            and _assigns(statement.then_branch, name)
            and _assigns(statement.else_branch, name)
        )
    return False


def is_assigned_first(statements, name) -> bool:
    """Whether the first of ``statements`` that reads, writes or leaves ``name`` behind assigns it on every path."""
    for statement in statements or []:
        if _assigns(statement, name):
            return True
        if _mentions(statement, name):
            return False
    return False
