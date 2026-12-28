"""Local reinterpretations must be distinguished from direct casts of a module buffer."""

import pytest

from crosstl.translator import ast as A
from crosstl.translator import parse
from crosstl.translator.semantics import private_views
from crosstl.translator.semantics.hub_types import call_name


def _lower(body, parameter="int n"):
    program = parse(
        f"shader K {{ RWStructuredBuffer<uint> words; void read({parameter}) {{ {body} }} }}"
    )
    private_views.lower_private_views(program, "opengl", "cuda")
    return next(f for f in program.functions if f.name == "read")


def test_external_only_cast_does_not_need_a_private_rewrite(monkeypatch):
    def unexpected(*_args):
        pytest.fail("A module buffer has no private storage to rewrite")

    monkeypatch.setattr(private_views._Views, "_walk", unexpected)
    function = _lower("float* p = (float*)words; float acc = p[n];")
    assert any(isinstance(node, A.PointerReinterpretNode) for node in function.walk())


@pytest.mark.parametrize(
    "parameter, declaration", [("int n", "uint words[2];"), ("uint words[2]", "")]
)
def test_local_or_parameter_array_hiding_a_buffer_still_supplies_a_view(
    parameter, declaration
):
    function = _lower(
        declaration + "float* p = (float*)words; float acc = p[1];", parameter
    )
    assert not any(
        isinstance(node, A.PointerReinterpretNode) for node in function.walk()
    )
    assert any(
        isinstance(node, A.FunctionCallNode) and call_name(node) == "asfloat"
        for node in function.walk()
    )


def test_mixed_casts_keep_the_buffer_pointer_and_rewrite_the_private_address():
    function = _lower("float* p = (float*)words; float x = p[n]; int bits = *(int*)&x;")
    casts = [
        node for node in function.walk() if isinstance(node, A.PointerReinterpretNode)
    ]
    assert [node.expression.name for node in casts] == ["words"]
    assert any(
        isinstance(node, A.FunctionCallNode) and call_name(node) == "asint"
        for node in function.walk()
    )


def test_a_dynamic_subword_write_keeps_the_pointer_and_both_stores():
    function = _lower(
        "uint x = 3u; uint16_t* halves = (uint16_t*)&x; halves[0] = 1u; halves[n] = 4u;"
    )
    stores = [node for node in function.walk() if isinstance(node, A.AssignmentNode)]
    assert [node.target.array_expr.name for node in stores] == ["halves", "halves"]
    assert [
        node.name for node in function.walk() if isinstance(node, A.VariableNode)
    ] == ["x", "halves"]
