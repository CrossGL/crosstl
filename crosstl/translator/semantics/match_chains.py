"""The arms of a Rust ``match`` or ``if let`` as one chain of ``if`` and ``else``.

The importer tests each arm on its own and notes in a flag whether an earlier one matched, which also fits arms with
guards::

    bool _rust_match_matched_0 = false;
    if (!_rust_match_matched_0) { if (hit.is_some) { _rust_match_matched_0 = true; a = hit.value; } }
    if (!_rust_match_matched_0) { a = 0.0; }

Where an arm's test decides alone, :func:`join_match_arms` writes ``if (hit.is_some) { a = hit.value; } else { a = 0.0; }``.
The shader then keeps no flag, and a target that checks whether a variable was assigned on every path sees that it was.
Arms behind the last guard are joined below one test of the flag.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import iter_functions
from .rewrite import iter_subtree_nodes

__all__ = ["join_match_arms"]

_FLAG = "_rust_match_matched_"


def _is_flag(node, name):
    return isinstance(node, A.IdentifierNode) and node.name == name


def _is_open(node, name):
    """Whether ``node`` is ``!flag``."""
    return (
        isinstance(node, A.UnaryOpNode)
        and node.operator == "!"
        and _is_flag(node.operand, name)
    )


def _uses(node, name):
    return sum(_is_flag(item, name) for item in iter_subtree_nodes(node))


def _tests(condition, name):
    """The conditions that ``!flag && a && b`` adds to the flag, or ``None`` where it does not start with the flag."""
    added = []
    while isinstance(condition, A.BinaryOpNode) and condition.operator == "&&":
        added.append(condition.right)
        condition = condition.left
    return added[::-1] if _is_open(condition, name) else None


def _statements(node):
    return node.statements if isinstance(node, A.BlockNode) else [node]


def _sets_flag(statement, name):
    if isinstance(statement, A.ExpressionStatementNode):
        statement = statement.expression
    return isinstance(statement, A.AssignmentNode) and _is_flag(statement.target, name)


def _arm(statement, name):
    """``(tests, body)`` of an arm that its tests decide alone, else ``None``."""
    if not isinstance(statement, A.IfNode) or statement.else_branch is not None:
        return None
    tests = _tests(statement.condition, name)
    if tests is None:
        return None
    body = _statements(statement.then_branch)
    while (
        len(body) == 1
        and isinstance(body[0], A.IfNode)
        and body[0].else_branch is None
        and _uses(body[0].then_branch, name)
    ):
        tests.append(body[0].condition)
        body = _statements(body[0].then_branch)
    kept = [item for item in body if not _sets_flag(item, name)]
    if len(kept) < len(body) - 1 or any(_uses(item, name) for item in (*tests, *kept)):
        return None
    if len(kept) == len(body) and tests:
        return None
    return tests, kept


def _conjunction(tests):
    condition = tests[0]
    for test in tests[1:]:
        condition = A.BinaryOpNode(condition, "&&", test)
    return condition


def _chain(arms):
    """The statements of the joined ``arms``."""
    tail = None
    for tests, body in reversed(arms):
        block = A.BlockNode(body)
        tail = A.IfNode(_conjunction(tests), block, tail) if tests else block
    return [tail]


def _join(statements):
    index = 0
    while index < len(statements):
        declared = statements[index]
        index += 1
        name = getattr(declared, "name", None)
        if not isinstance(declared, A.VariableNode) or not str(name).startswith(_FLAG):
            continue
        end = index
        while (
            end < len(statements)
            and isinstance(statements[end], A.IfNode)
            and _tests(statements[end].condition, name) is not None
        ):
            end += 1
        if any(_uses(item, name) for item in statements[end:]):
            continue
        arms, start = [], end
        while start > index and (arm := _arm(statements[start - 1], name)) is not None:
            if arms and not arm[0]:
                # Nothing runs behind an arm without a test.
                arms = []
            arms.insert(0, arm)
            start -= 1
        if not arms:
            continue
        joined = _chain(arms)
        if start == index:
            statements[index - 1 : end] = joined
            index -= 1
        elif len(arms) > 1:
            open_flag = A.UnaryOpNode("!", A.IdentifierNode(name))
            statements[start:end] = [A.IfNode(open_flag, A.BlockNode(joined))]


def join_match_arms(program, source) -> None:
    """Join the arms of the matches that the Rust importer wrote into ``program``."""
    if source != "rust" or not isinstance(program, A.ShaderNode):
        return
    for function in iter_functions(program):
        body = function.body
        if body is None:
            continue
        for node in list(iter_subtree_nodes(body)):
            if isinstance(node, A.BlockNode):
                _join(node.statements)
