"""Direct and transitive effects of a single expression."""

from crosstl.translator import ast as A
from crosstl.translator.semantics import expression_effects, reference_call_order


def _call(name, *arguments):
    return A.FunctionCallNode(A.IdentifierNode(name), list(arguments))


def _function(name, *body):
    number = A.PrimitiveType("int")
    parameter = A.ParameterNode("p", number, qualifiers=["inout"])
    return A.FunctionNode(name, number, [parameter], A.BlockNode(list(body)))


def _effects(*functions):
    program = A.ShaderNode(
        "effects", A.ExecutionModel.COMPUTE_KERNEL, functions=list(functions)
    )
    return expression_effects.ExpressionEffects(program)


def test_one_read_of_an_expression_is_enough_for_reads_writes_and_calls(monkeypatch):
    effects = _effects()
    walk = reference_call_order.iter_subtree_nodes
    visits = []

    def traced(root):
        visits.append(root)
        yield from walk(root)

    for module in (expression_effects, reference_call_order):
        monkeypatch.setattr(module, "iter_subtree_nodes", traced)

    index = A.UnaryOpNode("++", A.IdentifierNode("i"), is_postfix=True)
    value = _call("atomicAdd", A.IdentifierNode("count"), index)
    reads, writes = effects.of(value)
    assert {"count", "i"} <= reads
    assert writes == {"count", "i"}
    assert len(visits) == 1


def test_a_call_does_not_enumerate_unrelated_functions():
    class ByName(dict):
        def __iter__(self):
            raise AssertionError("enumerated all helper names")

    effects = _effects(_function("advance", A.UnaryOpNode("++", A.IdentifierNode("p"))))
    effects.groups = ByName(effects.groups)
    assert effects.of(A.IdentifierNode("x")) == ({"x"}, set())
    assert effects.of(_call("advance", A.IdentifierNode("x")))[1] == {"x"}


def test_global_effects_of_overloads_do_not_include_their_formal_parameters():
    load = _function(
        "copy", A.AssignmentNode(A.IdentifierNode("p"), A.IdentifierNode("input"))
    )
    store = _function(
        "copy", A.AssignmentNode(A.IdentifierNode("output"), A.IdentifierNode("p"))
    )
    forward = _function("forward", _call("copy", A.IdentifierNode("p")))
    effects = _effects(load, store, forward)
    for name in ("first", "second"):
        reads, writes = effects.of(_call("forward", A.IdentifierNode(name)))
        assert {name, "input", "output"} <= reads
        assert "p" not in reads
        assert writes == {name, "output"}
