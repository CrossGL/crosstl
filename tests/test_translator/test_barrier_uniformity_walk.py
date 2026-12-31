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


def test_nested_writes_still_make_a_barrier_condition_vary(monkeypatch):
    program = parse("""shader Local {
        uvec2 next_value(out uint y) { y = gl_LocalInvocationID.x; return uvec2(y); }
        void work(uint lane) {
            uint x = 0u; uint y = 0u; uint z = 0u;
            uint source[4];
            if (lane != 0u) {
                uint v = source[x++] + next_value(y).x;
            }
            if (z != y) { barrier(); }
        }
    }""")
    function = program.functions[1]
    statements = function.body.statements
    # Even an identifier can carry a structural child added by a frontend.
    name = A.IdentifierNode("source")
    name.extra = A.AssignmentNode(A.IdentifierNode("z"), A.IdentifierNode("lane"))
    statements.insert(-1, A.ExpressionStatementNode(name))
    facts = exits._Program(program, "vulkan")
    checked = set()
    written = exits._written

    def record(node):
        checked.add(type(node))
        return written(node)

    monkeypatch.setattr(exits, "_written", record)
    values = exits._Uniformity(facts, function, set())
    assert {"x", "y", "z", "v", "lane"} <= values.varying
    assert values.value(name)
    assert not values.value(statements[-1].condition)
    assert {A.AssignmentNode, A.UnaryOpNode} <= checked
    assert checked.isdisjoint({A.ArrayAccessNode, A.BinaryOpNode, A.IdentifierNode})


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


def _watch_branch(program, body, monkeypatch):
    function = program.functions[-1]
    facts = exits._Program(program, "opengl")
    rewrite = branches._Branches(facts, function, set())
    rewrite.values = exits._Uniformity(facts, function, set())
    nodes = branches._nodes
    scans = []

    def record(root):
        if root is body:
            scans.append(root)
        return nodes(root)

    monkeypatch.setattr(branches, "_nodes", record)
    return rewrite, scans


def test_branch_declarations_and_writes_share_one_walk(monkeypatch):
    program = parse("""shader K {
            void change(out uint p) { p = gl_LocalInvocationID.x; }
            void work() {
                uint stable = 3u;
                uint direct = 1u;
                uint indirect = 2u;
                uint alias = 4u;
                uint repeated = 5u;
                { uint repeated = 7u; }
                direct++;
                change(indirect);
            }
        }""")
    function = program.functions[-1]
    body = function.body.statements
    body.append(
        A.ExpressionStatementNode(A.UnaryOpNode("&", A.IdentifierNode("alias")))
    )
    rewrite, scans = _watch_branch(program, body, monkeypatch)
    rewrite.settle(body)
    assert rewrite.settled == {"stable"}
    assert rewrite.computed == {"direct", "indirect", "alias", "repeated"}
    assert scans == [body]
    body.append(
        A.ExpressionStatementNode(A.UnaryOpNode("++", A.IdentifierNode("stable")))
    )
    rewrite.settle(body)
    assert not rewrite.settled
    assert "stable" in rewrite.computed
    assert scans == [body, body]


@pytest.mark.parametrize("extra", ["", "{ uint i = 2u; }", "i++;", "change(i);"])
def test_only_an_untouched_loop_counter_can_keep_all_lanes_in_step(monkeypatch, extra):
    program = parse(
        """shader K {
            void change(out uint p) { p = gl_LocalInvocationID.x; }
            void work() {
                for (uint i = 0u; i < 3u; i += 1u) {
                    barrier(); """
        + extra
        + """
                }
            }
        }"""
    )
    function = program.functions[-1]
    loop = function.body.statements[0]
    rewrite, scans = _watch_branch(program, loop.body, monkeypatch)
    rewrite.computed = set()
    assert rewrite.counts(loop) is (not extra)
    assert scans == [loop.body]
