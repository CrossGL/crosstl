"""Write a function that returns early so that its only ``return`` is its last statement.

What follows an ``if`` with a returning branch runs exactly when no returning branch was taken, so it moves into the one
branch that does not return::

    if (row >= rows) { return; }          if (row >= rows) { }
    dst[row] = sum(row);                  else { dst[row] = sum(row); }

Where several branches go on, a flag that every ``return`` sets guards what follows instead. A function that returns a
value stores it in a local first. Nothing is written twice. A function that returns from inside a loop or a ``switch``
has no such form.
"""

from __future__ import annotations

from .. import ast as A
from .rewrite import clone

__all__ = ["can_write_single_exit", "single_exit_body"]


class _NoSingleExit(Exception):
    """The function returns from inside a loop or a ``switch``."""


class _NeedsFlag(Exception):
    """No branch can hold what follows an ``if``."""


def single_exit_body(function, statements, fresh):
    """The statements of ``function`` with one ``return`` at the end, or ``None`` when they have no such form.

    ``statements`` is its body, which is not changed. ``fresh(stem)`` gives the new locals their names.
    """
    final = statements[-1] if statements else None
    if not any(_returns(item) for item in statements if item is not final) and (
        isinstance(final, A.ReturnNode) or not _returns(final)
    ):
        return [clone(item) for item in statements]
    has_value = _returns_value(statements)
    value = fresh("returned") if has_value else None
    flag = None
    try:
        try:
            placed = _Placement(value).place([clone(item) for item in statements])
        except _NeedsFlag:
            flag = fresh("has_returned")
            placed = _Placement(value, flag).place([clone(i) for i in statements])
    except _NoSingleExit:
        return None
    body, leaves = placed
    if has_value and not leaves:
        return None
    if flag is not None:
        kind = A.PrimitiveType("bool")
        body.insert(0, A.VariableNode(flag, kind, A.LiteralNode(False, kind)))
    if has_value:
        body.insert(0, A.VariableNode(value, clone(function.return_type), None))
        body.append(A.ReturnNode(A.IdentifierNode(value)))
    return body


def can_write_single_exit(statements):
    """Check the same placement as single_exit_body without cloning or editing the body.

    A guard is always available for this check. Only a reachable return in an
    unsupported statement or a missing value on some path can prevent placement.
    """
    try:
        _, leaves = _Placement(None, check_only=True).place(statements)
    except _NoSingleExit:
        return False
    return leaves or not _returns_value(statements)


def _returns_value(statements):
    return any(
        isinstance(item, A.ReturnNode) and item.value is not None
        for statement in statements
        for item in statement.walk()
    )


def _returns(node):
    return node is not None and any(isinstance(i, A.ReturnNode) for i in node.walk())


class _Placement:
    """Moves what follows a ``return`` out of its way; ``flag``, when there is one, says that a ``return`` was met."""

    def __init__(self, value, flag=None, *, check_only=False):
        self.check_only = check_only
        self.value = value
        self.flag = flag

    def place(self, statements):
        """``(statements, leaves)`` without a ``return``; ``leaves`` says whether every path through them had one."""
        result = []
        for index, statement in enumerate(statements):
            if isinstance(statement, A.ReturnNode):
                if self.check_only:
                    return result, True
                if statement.value is not None:
                    result.append(_store(self.value, statement.value))
                if self.flag is not None:
                    literal = A.LiteralNode(True, A.PrimitiveType("bool"))
                    result.append(_store(self.flag, literal))
                return result, True
            if not _returns(statement):
                result.append(statement)
                continue
            rest = statements[index + 1 :]
            if isinstance(statement, A.BlockNode):
                placed, leaves = self.place(statement.statements)
                moved = [A.BlockNode(placed)]
                if rest and not leaves:
                    moved, leaves = self.guarded(moved, rest)
            elif isinstance(statement, A.IfNode):
                moved, leaves = self.after_branches(statement, rest)
            else:
                raise _NoSingleExit
            return [*result, *moved], leaves
        return result, False

    def guarded(self, statements, rest):
        """``statements``, then ``rest`` where they met no ``return``."""
        if self.check_only:
            return self.place(rest)
        if self.flag is None:
            raise _NeedsFlag
        placed, leaves = self.place(rest)
        going_on = A.UnaryOpNode("!", A.IdentifierNode(self.flag))
        return [*statements, A.IfNode(going_on, A.BlockNode(placed))], leaves

    def after_branches(self, node, rest):
        """``node`` with ``rest`` in the only branch that goes on, or followed by ``rest`` under the flag."""
        bodies = [node.then_branch, *(node.else_if_bodies or []), node.else_branch]
        branches = [_statements(body) for body in bodies]
        going_on = [branch for branch in branches if not _always_returns(branch)]
        is_moved = len(going_on) == 1 and not _captures(going_on[0], rest)
        placed = [
            self.place(
                [*branch, *rest] if is_moved and branch is going_on[0] else branch
            )
            for branch in branches
        ]
        if not self.check_only:
            blocks = [A.BlockNode(statements) for statements, _leaves in placed]
            node.then_branch = node.if_body = blocks[0]
            node.else_if_bodies = blocks[1:-1]
            node.else_branch = node.else_body = blocks[-1] if placed[-1][0] else None
        leaves = all(leaves for _placed, leaves in placed)
        if is_moved or leaves or not rest:
            return [node], leaves
        return self.guarded([node], rest)


def _store(name, value):
    return A.ExpressionStatementNode(A.AssignmentNode(A.IdentifierNode(name), value))


def _always_returns(statements):
    """Whether control never leaves ``statements`` at their end."""
    for statement in statements:
        if isinstance(statement, A.ReturnNode):
            return True
        if isinstance(statement, A.BlockNode) and _always_returns(statement.statements):
            return True
        if isinstance(statement, A.IfNode) and statement.else_branch is not None:
            bodies = [statement.then_branch, *(statement.else_if_bodies or [])]
            if all(
                _always_returns(_statements(body))
                for body in [*bodies, statement.else_branch]
            ):
                return True
    return False


def _captures(inside, rest):
    """Whether a local of ``inside`` has a name that ``rest`` uses."""
    declared = {item.name for item in inside if isinstance(item, A.VariableNode)}
    return bool(declared) and any(
        getattr(item, "name", None) in declared
        for statement in rest
        for item in statement.walk()
    )


def _statements(branch):
    if branch is None:
        return []
    if isinstance(branch, list):
        return branch
    return list(branch.statements) if isinstance(branch, A.BlockNode) else [branch]
