"""Barrier uniformity reads the original tree and the temporary all-lanes branch separately."""

import pytest

from crosstl.translator import ast as A
from crosstl.translator import parse
from crosstl.translator.semantics import barriers_in_branches as branches
from crosstl.translator.semantics import exits_before_barriers as exits
from crosstl.translator.semantics.hub_types import call_name


def test_children_are_shared_only_until_the_varying_names_settle(monkeypatch):
    program = parse("""shader K {
            void work(uint lane) {
                uint x = 0u; uint y = 0u; uint z = 0u;
                uint total = 1u + 2u;
                x = y; y = z; z = lane;
            }
        }""")
    function = program.functions[0]
    expression = function.body.statements[3].initial_value
    facts = exits._Program(program, "opengl")
    visits = []
    children = exits._children

    def record(node):
        if node is expression:
            visits.append(node)
        return children(node)

    monkeypatch.setattr(exits, "_children", record)
    values = exits._Uniformity(facts, function, set())
    assert {"x", "y", "z"} <= values.varying
    assert len(visits) == 1
    assert values.value(expression)
    expression.right = A.IdentifierNode("lane")
    assert not values.value(expression)


@pytest.mark.parametrize("fail", [False, True])
def test_nested_arms_are_restored_even_when_analysis_fails(monkeypatch, fail):
    program = parse("""shader K {
            void work(uint lane) {
                if (lane != 0u) {
                    if (lane < 4u) {
                        if (lane == 2u) { barrier(); }
                    }
                }
            }
        }""")
    function = program.functions[0]
    statements = function.body.statements
    outer = statements[0]
    rewrite = branches._Branches(exits._Program(program, "opengl"), function, set())
    copies = []
    clone = branches.clone
    analyze = branches._Uniformity

    def record(node):
        copied = clone(node)
        middle = copied.statements[0]
        inner = middle.then_branch.statements[0]
        copies.append((copied, middle, inner))
        return copied

    def uniformity(*args):
        if copies:
            assert statements[0] is copies[0][0]
            assert not any(isinstance(node, A.IfNode) for node in statements[0].walk())
            if fail:
                raise ValueError("uniformity interrupted")
        return analyze(*args)

    monkeypatch.setattr(branches, "clone", record)
    monkeypatch.setattr(branches, "_Uniformity", uniformity)
    if fail:
        with pytest.raises(ValueError, match="uniformity interrupted"):
            rewrite.opened(outer, statements, 0)
    else:
        made = rewrite.opened(outer, statements, 0)
        assert isinstance(made, A.BlockNode)
        assert (
            sum(
                isinstance(node, A.FunctionCallNode) and call_name(node) == "barrier"
                for node in made.walk()
            )
            == 1
        )
        assert {
            node.operator for node in made.walk() if isinstance(node, A.BinaryOpNode)
        } >= {"!=", "<", "=="}
    assert statements[0] is outer
    assert outer.then_branch is outer.if_body
    ((copied, middle, inner),) = copies
    assert copied.statements[0] is middle
    assert middle.then_branch is middle.if_body
    assert middle.then_branch.statements[0] is inner
