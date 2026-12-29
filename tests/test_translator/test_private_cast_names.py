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


def test_a_dynamic_subword_write_goes_to_the_variable():
    function = _lower(
        "uint x = 3u; uint16_t* halves = (uint16_t*)&x; halves[0] = 1u; halves[n] = 4u;"
    )
    stores = [
        node
        for node in function.walk()
        if isinstance(node, A.FunctionCallNode) and "store" in call_name(node)
    ]
    assert [node.arguments[0].name for node in stores] == ["x", "x"]
    assert not any(
        isinstance(node, A.IdentifierNode) and node.name == "halves"
        for node in function.walk()
    )


def test_multiple_private_pointer_offsets_share_a_scan(monkeypatch):
    visits = {}

    def counted(read):
        def children(node):
            if isinstance(node, A.BlockNode):
                visits[id(node)] = visits.get(id(node), 0) + 1
            return read(node)

        return children

    for name in ("child_slot_list", "child_values"):
        monkeypatch.setattr(private_views, name, counted(getattr(private_views, name)))
    first = "uint a=1u; float* p=(float*)&a; float x=*p;"
    one = _lower(first)
    many = _lower(
        first
        + "uint b=2u; float* q=(float*)&b; float y=*(q+0);"
        + "uint c=3u; float* r=(float*)&c; float z=r[0];"
    )
    assert visits[id(many.body)] == visits[id(one.body)]
    assert not any(isinstance(n, A.PointerReinterpretNode) for n in many.walk())
    assert (
        sum(
            isinstance(n, A.FunctionCallNode) and call_name(n) == "asfloat"
            for n in many.walk()
        )
        == 3
    )


def test_retry_restores_a_nested_step_and_store_without_copying_the_body(
    monkeypatch,
):
    original = private_views.copy.deepcopy

    def checked(value, *args, **kwargs):
        if isinstance(value, A.BlockNode):
            pytest.fail("A retry needs only the replaced children")
        return original(value, *args, **kwargs)

    monkeypatch.setattr(private_views.copy, "deepcopy", checked)
    function = _lower(
        "uint a=1u; uint b=2u; float* p=(float*)&a; float x=*p;"
        "if (n>0) { uint16_t* q=(uint16_t*)&b; q[0]++; q[n]=4u; take(q); }"
    )
    nodes = list(function.walk())
    assert [n.name for n in nodes if isinstance(n, A.VariableNode)] == [
        "a",
        "b",
        "x",
        "q",
    ]
    [step] = [n for n in nodes if isinstance(n, A.UnaryOpNode) and n.operator == "++"]
    assert step.operand.array_expr.name == "q"
    [store] = [n for n in nodes if isinstance(n, A.AssignmentNode)]
    assert store.left is store.target
    assert store.right is store.value
    assert store.target.array_expr.name == "q"
    assert store.target.index_expr.name == "n"
    assert [call_name(n) for n in nodes if isinstance(n, A.FunctionCallNode)] == [
        "asfloat",
        "take",
    ]


@pytest.mark.parametrize(
    "pointer, escape",
    [
        ("q", "take(q);"),
        ("q", "float* alias=q;"),
        # Lowering the first load introduces a call before this local hides its name.
        ("asfloat", ""),
    ],
)
def test_later_declaration_keeps_an_escaped_or_shadowed_pointer(pointer, escape):
    function = _lower(
        "uint a=1u; uint b=2u; float* p=(float*)&a; float x=*p;"
        f"float* {pointer}=(float*)&b; {escape} float y=*{pointer};"
    )
    [cast] = [n for n in function.walk() if isinstance(n, A.PointerReinterpretNode)]
    assert cast.expression.operand.name == "b"
    [read] = [
        n for n in function.walk() if isinstance(n, A.VariableNode) and n.name == "y"
    ]
    assert read.initial_value.operand.name == pointer


@pytest.mark.parametrize(
    "inner",
    [
        "if (n > 0) { uint16_t* part=(uint16_t*)&b; part[0]=1u; }",
        "for (uint16_t* part=(uint16_t*)&b; n > 0; --n) { part[0]=1u; }",
    ],
)
def test_outer_view_is_restored_after_a_shadowing_block_or_loop(inner):
    function = _lower(
        "uint a=1u; uint b=2u; uint16_t* part=(uint16_t*)&a;" + inner + "part[0]=2u;"
    )
    assert not any(isinstance(n, A.PointerReinterpretNode) for n in function.walk())
    assert [
        node.arguments[0].name
        for node in function.walk()
        if isinstance(node, A.FunctionCallNode)
        and call_name(node).startswith("cgl_view_store_")
    ] == ["b", "a"]


def test_an_escape_keeps_the_for_initializer_and_all_its_uses():
    function = _lower(
        "uint bits=1u; for (uint16_t* part=(uint16_t*)&bits; n > 0; --n) "
        "{ part[0]=1u; part[n]=2u; take(part); }"
    )
    [loop] = [node for node in function.walk() if isinstance(node, A.ForNode)]
    assert loop.init.name == "part"
    assert isinstance(loop.init.initial_value, A.PointerReinterpretNode)
    stores = [n for n in loop.body.walk() if isinstance(n, A.AssignmentNode)]
    assert [s.target.array_expr.name for s in stores] == ["part", "part"]


def test_a_shadowing_scalar_keeps_its_initializer():
    function = _lower(
        "uint bits=1u; float* value=(float*)&bits;"
        "if (n > 0) { float value=side_effect(); } float result=*value;"
    )
    assert [
        call_name(node)
        for node in function.walk()
        if isinstance(node, A.FunctionCallNode)
    ] == [
        "side_effect",
        "asfloat",
    ]
