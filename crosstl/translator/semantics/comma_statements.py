"""The comma operator in a statement becomes statements, for the targets without the operator.

``a = 1, b = 2;`` runs its operands from left to right and discards their values, which is what two statements do, and
``x = (i++, i * 2);``, ``int x = (i++, i * 2);`` and ``return (i++, i * 2);`` run every operand but the last first (C11
section 6.5.17, GLSL 4.60 section 5.9). Rust and Mojo have no comma operator, and their generators refused each.
:func:`split_comma_statements` writes the statements before generation. The value of an assignment moves only behind
a plain variable, whose place has no index or call that the operands could change. A comma expression anywhere else,
such as a loop's condition, is left to the generators.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import iter_functions
from .rewrite import child_slot_list, get_child, set_child

__all__ = ["split_comma_statements"]

TARGETS = frozenset({"rust", "rust-gpu", "mojo"})
# Declarations whose initializer does not run where the declaration stands.
_DEFERRED = frozenset({"static", "const", "constexpr", "shared", "groupshared"})
# Fields that can hold a list of statements that run in order; a block's own list is one as well.
_STATEMENT_LISTS = (
    (A.CaseNode, "statements"),
    (A.SwitchNode, "default_case"),
    (A.FunctionNode, "body"),
)


def split_comma_statements(program, target, targets=TARGETS) -> int:
    """Split the comma expressions that are statements or a statement's value; returns how many statements."""
    if str(target or "").lower() not in targets or not isinstance(
        program, A.ShaderNode
    ):
        return 0
    splitter = _Splitter()
    for function in iter_functions(program):
        splitter.visit(function)
    return splitter.split


class _Splitter:
    def __init__(self):
        self.split = 0

    def visit(self, node):
        if isinstance(node, A.BlockNode):
            node.statements = self.statements(node.statements)
            return
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if key is None and _is_body(node, field):
                parts = self.statements([child])
                if len(parts) > 1:
                    set_child(node, field, key, A.BlockNode(parts))
                    continue
            self.visit(child)
        for kind, field in _STATEMENT_LISTS:
            if isinstance(node, kind) and isinstance(getattr(node, field, None), list):
                setattr(node, field, self.statements(getattr(node, field)))

    def statements(self, statements):
        written = []
        for statement in statements or []:
            parts = _parts(statement)
            if len(parts) > 1:
                self.split += 1
            for part in parts:
                self.visit(part)
            written.extend(parts)
        return written


def _is_body(node, field):
    """Whether the statement in ``field`` runs as a whole: a loop's initializer and update stay expressions."""
    if isinstance(node, A.IfNode):
        return field in ("then_branch", "else_branch")
    return (
        isinstance(node, (A.ForNode, A.ForInNode, A.WhileNode, A.DoWhileNode))
        and field == "body"
    )


def _operands(expression):
    """The operands of a comma expression, nested ones included, or ``[expression]``."""
    if not isinstance(expression, A.CommaExpressionNode) or not expression.expressions:
        return [expression]
    return [part for operand in expression.expressions for part in _operands(operand)]


def _parts(statement):
    """The statements ``statement`` runs as, itself last unless it is a comma expression."""
    if isinstance(statement, A.ExpressionStatementNode):
        if getattr(statement, "is_tail_expression", False):
            return [statement]
        parts = []
        for operand in _operands(statement.expression):
            parts.extend(_assignment_parts(operand))
        if len(parts) == 1:
            return [statement]
        return [_statement(part, statement) for part in parts]
    if isinstance(statement, A.AssignmentNode):
        parts = _assignment_parts(statement)
        return [_statement(part, statement) for part in parts[:-1]] + parts[-1:]
    if type(statement) is A.VariableNode and not _DEFERRED & {
        str(qualifier).lower() for qualifier in statement.qualifiers or []
    }:
        return _value_parts(statement, "initial_value")
    if isinstance(statement, A.ReturnNode):
        return _value_parts(statement, "value")
    return [statement]


def _assignment_parts(expression):
    if (
        isinstance(expression, A.AssignmentNode)
        and expression.operator == "="
        and isinstance(expression.target, A.IdentifierNode)
    ):
        *before, value = _operands(expression.value)
        if before:
            set_child(expression, "value", None, value)
            return [*before, expression]
    return [expression]


def _value_parts(statement, field):
    *before, value = _operands(getattr(statement, field, None))
    if before:
        set_child(statement, field, None, value)
    return [_statement(part, statement) for part in before] + [statement]


def _statement(expression, origin):
    statement = A.ExpressionStatementNode(expression)
    statement.source_location = getattr(origin, "source_location", None)
    return statement
