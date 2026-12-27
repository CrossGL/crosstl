"""Conditions in parentheses: ``while (p) { f(a, b); }`` is a loop with a body, not a structure ``p{...}``."""

import pytest

import crosstl
from crosstl.translator import ast as A
from crosstl.translator import parse

_PROGRAM = """shader main {{
    struct S {{ uint v; }};
    void f(uint a, uint b) {{ }}
    compute {{ void run(uint tid @gl_GlobalInvocationID) {{ uint p = 0; uint q = 0; {statement} }} }}
}}"""


def _statement(text, kind):
    program = parse(_PROGRAM.format(statement=text))
    return next(node for node in program.walk() if isinstance(node, kind))


def _names(node):
    return [n.name for n in node.walk() if isinstance(n, A.IdentifierNode)]


@pytest.mark.parametrize(
    "text",
    [
        "while (p) { f(p, 1); }",
        "while ((p)) { uint a = 1, b = 2; }",
        "while p { f(p, q); }",
        "while (p) ++q;",
        "while (p) f(p, q);",
        "while (p) { }",
    ],
)
def test_a_name_in_parentheses_is_the_whole_condition(text):
    condition = _statement(text, A.WhileNode).condition
    assert isinstance(condition, A.IdentifierNode) and condition.name == "p"


@pytest.mark.parametrize("operator", ["&&", "<", "-", "&"])
def test_a_condition_may_start_with_parentheses(operator):
    loop = _statement(f"while (p) {operator} q {{ f(p, q); }}", A.WhileNode)
    assert loop.condition.operator == operator and _names(loop.condition) == ["p", "q"]


def test_a_structure_may_be_built_inside_the_parentheses():
    condition = _statement("while (p == S{1}.v) { f(p, q); }", A.WhileNode).condition
    assert any(isinstance(node, A.ConstructorNode) for node in condition.walk())


@pytest.mark.parametrize(
    "text,kind,field",
    [
        ("while (p++, p < 3) { f(p, q); }", A.WhileNode, "condition"),
        ("if (p++, p < 3) { f(p, q); }", A.IfNode, "condition"),
        ("switch (p++, q) { case 0: f(p, q); }", A.SwitchNode, "expression"),
    ],
)
def test_a_condition_may_use_the_comma_operator(text, kind, field):
    condition = getattr(_statement(text, kind), field)
    assert isinstance(condition, A.CommaExpressionNode)
    assert len(condition.expressions) == 2


@pytest.mark.parametrize("target", ["directx", "opengl", "wgsl", "metal"])
def test_a_loop_over_a_flag_keeps_its_body(tmp_path, target):
    path = tmp_path / "kernel.metal"
    path.write_text("""#include <metal_stdlib>
using namespace metal;
void put(device float* out, uint at, float value) { out[at] = value; }
kernel void run(device float* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
  bool more = true; uint n = 0;
  while (more) { put(out, n, 2.0f); n++; more = n < 3; }
}""")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "while" in code or "loop" in code
