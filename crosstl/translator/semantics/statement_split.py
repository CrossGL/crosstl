"""Replacing one statement by several, wherever a function holds statements."""

from __future__ import annotations

from .. import ast as A
from .hub_types import iter_functions
from .rewrite import child_slot_list, clone, get_child, set_child

__all__ = [
    "StatementSplitter",
    "expression_statement",
    "header_parts",
    "is_body",
    "subtree",
]

# Fields that can hold a list of statements that run in order.
_STATEMENT_LISTS = (
    (A.BlockNode, "statements"),
    (A.CaseNode, "statements"),
    (A.SwitchNode, "default_case"),
    (A.FunctionNode, "body"),
)
_LABELLED = (A.CaseNode, A.SwitchNode)


def expression_statement(expression):
    return A.ExpressionStatementNode(expression)


def header_parts(part):
    """The declarations and expressions of a loop's initializer or update, in order."""
    if part is None:
        return []
    if isinstance(part, list):
        return [inner for item in part for inner in header_parts(item)]
    if isinstance(part, A.CommaExpressionNode):
        return header_parts(part.expressions)
    if isinstance(part, A.ExpressionStatementNode):
        return header_parts(part.expression)
    return [part]


def subtree(root):
    """Every node under ``root``, itself included, once each."""
    stack, seen = [root], set()
    while stack:
        node = stack.pop()
        if not isinstance(node, A.ASTNode) or id(node) in seen:
            continue
        seen.add(id(node))
        yield node
        stack.extend(
            get_child(node, field, key) for field, key in child_slot_list(node)
        )


def is_body(node, field):
    """Whether the statement in ``field`` runs as a whole: a loop's initializer and update stay expressions."""
    if isinstance(node, A.IfNode):
        return field in ("then_branch", "else_branch")
    return (
        isinstance(node, (A.ForNode, A.ForInNode, A.WhileNode, A.DoWhileNode))
        and field == "body"
    )


class StatementSplitter:
    """Asks :meth:`parts` what every statement of a program becomes, inner statements first."""

    def __init__(self, program):
        self.program = program
        self.split = 0
        self._names = None

    def parts(self, statement):
        """The statements that replace ``statement``, or ``None`` to keep it; for a subclass to decide."""
        return None

    def run(self) -> int:
        """Split the statements of every function; returns how many were replaced."""
        for function in iter_functions(self.program):
            if getattr(function, "body", None) is not None:
                self._visit(function)
        return self.split

    def local(self, prefix, var_type, value):
        """The declaration of a local with a name the program does not use, initialized from ``value``."""
        if self._names is None:
            self._names = {
                node.name
                for node in subtree(self.program)
                if isinstance(getattr(node, "name", None), str)
            }
        number = 0
        while f"{prefix}_{number}" in self._names:
            number += 1
        name = f"{prefix}_{number}"
        self._names.add(name)
        return A.VariableNode(name=name, var_type=clone(var_type), initial_value=value)

    def _visit(self, node):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            self._visit(child)
            if key is None and is_body(node, field):
                parts = self._parts(child)
                if parts is not None:
                    set_child(node, field, key, A.BlockNode(parts))
        for kind, field in _STATEMENT_LISTS:
            if isinstance(node, kind) and isinstance(getattr(node, field, None), list):
                written = []
                for statement in getattr(node, field):
                    parts = self._parts(statement)
                    if parts is None:
                        parts = [statement]
                    elif kind in _LABELLED and type(statement) is not A.VariableNode:
                        # C++ refuses a jump to a later label past a declaration.
                        parts = [A.BlockNode(parts)]
                    written.extend(parts)
                setattr(node, field, written)

    def _parts(self, statement):
        if isinstance(statement, A.BlockNode):
            return None
        parts = self.parts(statement)
        if parts is None:
            return None
        self.split += 1
        for part in parts:
            if getattr(part, "source_location", None) is None:
                part.source_location = getattr(statement, "source_location", None)
        return parts
