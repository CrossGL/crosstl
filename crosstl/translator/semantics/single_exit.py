"""Write a function that returns early so that its only ``return`` is its last statement.

What follows an ``if`` with a returning branch runs exactly when no returning branch was taken, so it moves into the one
branch that does not return::

    if (row >= rows) { return; }          if (row >= rows) { }
    dst[row] = sum(row);                  else { dst[row] = sum(row); }

Where several branches go on, a flag that every ``return`` sets guards what follows instead. A function that returns a
value stores it in a local first. Nothing is written twice. A ``return`` inside a loop or a ``switch`` becomes the flag
and a ``break`` where the caller asks for that (``leaves_loops``); otherwise such a function has no such form.
"""

from __future__ import annotations

from .. import ast as A
from .rewrite import clone

__all__ = ["can_write_single_exit", "single_exit_body"]


class _NoSingleExit(Exception):
    """The function returns from inside a loop or a ``switch``."""


class _NeedsFlag(Exception):
    """No branch can hold what follows an ``if``."""


_LOOPS = (A.ForNode, A.ForInNode, A.WhileNode, A.DoWhileNode, A.LoopNode)


def single_exit_body(function, statements, fresh, *, leaves_loops=False):
    """The statements of ``function`` with one ``return`` at the end, or ``None`` when they have no such form.

    ``statements`` is its body, which is not changed. ``fresh(stem)`` gives the new locals their names. With
    ``leaves_loops`` a ``return`` inside a loop or a ``switch`` ends that statement with a ``break``.
    """
    first = _first_early_return(statements)
    if first is None:
        return [clone(item) for item in statements]
    # The statements before the first possible return always run. Placement
    # cannot move them, even when a second attempt needs a flag.
    tail = statements[first:] if first else statements
    has_value = _returns_value(tail)
    value = fresh("returned") if has_value else None
    prefix = [clone(item) for item in statements[:first]]
    flag = None
    try:
        try:
            placement = _Placement(value, leaves_loops=leaves_loops)
            placed = placement.place([clone(item) for item in tail], first_returns=True)
        except _NeedsFlag:
            flag = fresh("has_returned")
            placement = _Placement(value, flag, leaves_loops=leaves_loops)
            placed = placement.place([clone(item) for item in tail], first_returns=True)
    except _NoSingleExit:
        return None
    body, leaves = placed
    if has_value and not leaves:
        return None
    body[:0] = prefix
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
    first = _first_early_return(statements)
    if first is None:
        return True
    tail = statements[first:] if first else statements
    try:
        _, leaves = _Placement(None, check_only=True).place(tail, first_returns=True)
    except _NoSingleExit:
        return False
    return leaves or not _returns_value(tail)


def _first_early_return(statements):
    """Index of the first statement with a return other than a final return on its own."""
    last = len(statements) - 1
    for index, statement in enumerate(statements):
        if isinstance(statement, A.ReturnNode):
            return None if index == last else index
        if _returns(statement):
            return index
    return None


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

    def __init__(self, value, flag=None, *, check_only=False, leaves_loops=False):
        self.check_only = check_only
        self.leaves_loops = leaves_loops
        self.value = value
        self.flag = flag

    def place(self, statements, *, first_returns=False):
        """``(statements, leaves)`` without a ``return``; ``leaves`` says whether every path through them had one."""
        result = []
        for index, statement in enumerate(statements):
            if isinstance(statement, A.ReturnNode):
                if self.check_only:
                    return result, True
                return [*result, *self.stored(statement)], True
            if not (first_returns and index == 0) and not _returns(statement):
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
            elif self.leaves_loops and isinstance(statement, (*_LOOPS, A.SwitchNode)):
                if self.flag is None:
                    raise _NeedsFlag
                self.leave(statement)
                moved, leaves = [statement], False
                if rest:
                    moved, leaves = self.guarded(moved, rest)
            else:
                raise _NoSingleExit
            return [*result, *moved], leaves
        return result, False

    def stored(self, node):
        """The statements that keep what the ``return`` ``node`` says."""
        found = []
        if node.value is not None:
            found.append(_store(self.value, node.value))
        if self.flag is not None:
            literal = A.LiteralNode(True, A.PrimitiveType("bool"))
            found.append(_store(self.flag, literal))
        return found

    def leave(self, node):
        """Make each ``return`` in the loop or ``switch`` ``node`` end it, with the flag set."""
        if isinstance(node, A.SwitchNode):
            for case in node.cases or []:
                case.statements = self.leaving(case.statements or [])
            if node.default_case is not None:
                node.default_case = self.left_branch(node.default_case)
        else:
            node.body = self.left_branch(node.body)

    def left_branch(self, branch):
        left = self.leaving(_statements(branch))
        return left if isinstance(branch, list) else A.BlockNode(left)

    def leaving(self, statements):
        result = []
        for statement in statements:
            if isinstance(statement, A.ReturnNode):
                return [*result, *self.stored(statement), A.BreakNode()]
            result.append(statement)
            if not _returns(statement):
                continue
            if isinstance(statement, A.BlockNode):
                statement.statements = self.leaving(statement.statements)
            elif isinstance(statement, A.IfNode):
                bodies = [statement.then_branch, *(statement.else_if_bodies or [])]
                left = [self.left_branch(body) for body in bodies]
                statement.then_branch = statement.if_body = left[0]
                statement.else_if_bodies = left[1:]
                if statement.else_branch is not None:
                    statement.else_branch = self.left_branch(statement.else_branch)
                    statement.else_body = statement.else_branch
            elif isinstance(statement, (*_LOOPS, A.SwitchNode)):
                self.leave(statement)
                went = A.IdentifierNode(self.flag)
                result.append(A.IfNode(went, A.BlockNode([A.BreakNode()])))
            else:
                raise _NoSingleExit
        return result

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
