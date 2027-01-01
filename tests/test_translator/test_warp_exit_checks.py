"""Checking a warp helper's exits must leave its body intact for later inlining."""

import pytest

from crosstl.translator import ast as A
from crosstl.translator.semantics import single_exit, warp_helpers


def _function(*statements, result="int"):
    return A.FunctionNode(
        "helper", A.PrimitiveType(result), [], A.BlockNode(list(statements))
    )


def test_checking_a_guarded_return_neither_clones_nor_rewrites(monkeypatch):
    branch = A.BlockNode([A.ReturnNode()])
    guard = A.IfNode(A.IdentifierNode("done"), branch)
    rest = A.ExpressionStatementNode(A.IdentifierNode("tail"))
    helper = _function(guard, rest, result="void")

    def unexpected(node):
        pytest.fail("checking exits should not copy the helper body")

    monkeypatch.setattr(single_exit, "clone", unexpected)
    assert not warp_helpers._returns_early(helper)
    assert guard.then_branch is guard.if_body is branch
    assert guard.else_branch is guard.else_body is None
    assert helper.body.statements == [guard, rest]


def test_check_and_rewrite_agree_on_reachable_and_unreachable_returns():
    flag = A.IdentifierNode("flag")
    value = A.ReturnNode(A.IdentifierNode("v"))
    loop = A.ForNode(None, flag, None, A.BlockNode([value]))
    switch = A.SwitchNode(flag, [A.CaseNode(flag, [value])])
    partial = A.IfNode(flag, A.BlockNode([value]))
    complete = A.IfNode(flag, A.BlockNode([value]), A.BlockNode([value]))
    for helper, refused in (
        (_function(loop), True),
        (_function(switch), True),
        (_function(partial), True),
        (_function(partial, value), False),
        (_function(complete, loop), False),
        (_function(partial, switch), True),
    ):
        assert warp_helpers._returns_early(helper) is refused
        rewritten = single_exit.single_exit_body(helper, helper.body.statements, str)
        assert (rewritten is None) is refused


def test_statements_before_a_guard_are_checked_once_and_stay_before_it(monkeypatch):
    first = A.VariableNode("saved", A.PrimitiveType("int"), A.IdentifierNode("input"))
    guard = A.IfNode(A.IdentifierNode("done"), A.BlockNode([A.ReturnNode()]))
    tail = A.ExpressionStatementNode(A.IdentifierNode("saved"))
    helper = _function(first, guard, tail, result="void")
    statements = helper.body.statements
    visited = []
    walk = A.VariableNode.walk

    def count(declaration):
        visited.append(declaration)
        return walk(declaration)

    monkeypatch.setattr(A.VariableNode, "walk", count)
    assert single_exit.can_write_single_exit(statements)
    assert visited == [first]
    visited.clear()
    local, branch = single_exit.single_exit_body(helper, statements, str)
    assert visited == [first]
    assert local is not first and local.name == "saved"
    assert branch.then_branch.statements == []
    assert branch.else_branch.statements[0].expression.name == local.name
    assert statements == [first, guard, tail]


def test_an_early_return_can_share_the_last_return_node():
    done = A.ReturnNode(A.IdentifierNode("value"))
    late = A.ExpressionStatementNode(A.IdentifierNode("unreachable"))
    helper = _function(done, late, done)
    rewritten = single_exit.single_exit_body(helper, helper.body.statements, str)
    assert isinstance(rewritten[-1], A.ReturnNode)
    assert not any(isinstance(item, A.ReturnNode) for item in rewritten[:-1])
    assert "unreachable" not in {
        node.name
        for item in rewritten
        for node in item.walk()
        if isinstance(node, A.IdentifierNode)
    }
    assert helper.body.statements == [done, late, done]
