"""HLSL output types an operator expression once per node while it generates it.

Generating ``c32 + z * (c31 + z * (... c0))`` typed the whole operator tree again at every level, so the time grew
with the square of the expression's depth.
"""

from __future__ import annotations

import inspect
import sys
import weakref

import pytest

import crosstl
from crosstl.translator.ast import BinaryOpNode, FunctionCallNode, IdentifierNode
from crosstl.translator.codegen import hlsl_expression_type_scope
from crosstl.translator.codegen.directx_codegen import HLSLCodeGen


def _horner(depth):
    expr = "c0"
    for k in range(1, depth + 1):
        expr = f"(c{k} + z * {expr})"
    constants = "\n".join(
        f"                float c{k} = float({k}) * 0.5;" for k in range(depth + 1)
    )
    return _expression_source(expr, constants)


def _expression_source(expr, constants=""):
    return f"""
    shader Horner {{
        compute {{
            layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
            buffer float* data;
            void main() {{
                uint i = gl_GlobalInvocationID.x;
                float z = data[i];
{constants}
                data[i] = {expr};
            }}
        }}
    }}
    """


ASSIGNMENT = """
shader Assign {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer int* data;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            int a = data[i];
            int b = (a += 3) * a + (a = 2) - a;
            data[i] = b + a;
        }
    }
}
"""

MIXED = """
shader Mixed {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* data;
        float scale(float x, int k) { return x * float(k); }
        void main() {
            uint i = gl_GlobalInvocationID.x;
            float x = data[i];
            int k = int(i) + 1;
            vec2 v = vec2(x, -x) * (x > 0.0 ? 2.0 : 0.5);
            data[i] = scale(v.x + v.y * x, k) + float(k * k - 1) / (x * x + 1.0);
        }
    }
}
"""


def _evaluations(source):
    """Generated HLSL and the number of times ``expression_result_type``'s own body ran."""
    body = inspect.unwrap(HLSLCodeGen.expression_result_type).__code__
    count = 0

    def profile(frame, event, _arg):
        nonlocal count
        if event == "call" and frame.f_code is body:
            count += 1

    ast = crosstl.translator.parse(source)
    sys.setprofile(profile)
    try:
        code = HLSLCodeGen().generate(ast)
    finally:
        sys.setprofile(None)
    return code, count


def test_typing_is_linear_in_the_expression_depth():
    _code16, count16 = _evaluations(_horner(16))
    _code32, count32 = _evaluations(_horner(32))
    # Quadratic typing gives about 4x the evaluations for twice the depth.
    assert count32 <= 2.5 * count16, (count16, count32)


def _calls(name, depth):
    return _expression_source((name + "(") * depth + "z" + ")" * depth)


@pytest.mark.parametrize("name", ["sin", "float"])
def test_typing_nested_calls_is_linear_in_depth(name):
    _, shallow = _evaluations(_calls(name, 12))
    _, deep = _evaluations(_calls(name, 24))
    assert shallow < deep <= 2.5 * shallow, (shallow, deep)


@pytest.mark.parametrize(
    "source",
    [_horner(12), ASSIGNMENT, MIXED, _calls("float", 12), _calls("sin", 12)],
    ids=["horner", "assignment", "mixed", "constructor", "intrinsic"],
)
def test_output_is_the_output_without_the_scope(monkeypatch, source):
    with_scope = HLSLCodeGen().generate(crosstl.translator.parse(source))
    monkeypatch.setattr(
        HLSLCodeGen, "generate_expression", HLSLCodeGen.generate_expression.__wrapped__
    )
    without_scope = HLSLCodeGen().generate(crosstl.translator.parse(source))
    assert with_scope == without_scope


def test_no_scope_outlives_the_generation():
    generator = HLSLCodeGen()
    generator.generate(crosstl.translator.parse(_horner(4)))
    assert generator.__dict__.get("_hlsl_expression_type_scope") is None


@pytest.mark.parametrize(
    "table", ["local_variable_types", "local_variable_source_types"]
)
def test_same_node_under_temporary_parameter_tables(table):
    generator = HLSLCodeGen()
    generator.local_variable_types = {"x": "int"}
    variable = IdentifierNode("x")
    tables = []

    class Parameters(dict):
        pass

    @hlsl_expression_type_scope.expression_type_scope
    def render(generator, _expression):
        caller = getattr(generator, table)
        for name in ("float", "int", "uint", "bool", "double"):
            # Each callee temporarily shadows the caller's x.
            setattr(generator, table, Parameters(x=name))
            tables.append(weakref.ref(getattr(generator, table)))
            try:
                expected = name if table == "local_variable_types" else "int"
                assert generator.expression_result_type(variable) == expected
                assert generator.hlsl_source_expression_type(variable) == name
            finally:
                setattr(generator, table, caller)
        assert generator.hlsl_source_expression_type(variable) == "int"

    render(generator, BinaryOpNode(variable, "+", variable))
    assert generator.__dict__.get("_hlsl_expression_type_scope") is None
    assert all(table_ref() is None for table_ref in tables)


def test_ordered_call_temporary_and_original_have_separate_types():
    generator = HLSLCodeGen()
    generator.local_variable_types = {"x": "int", "__crossgl_argument0": "float"}
    original = [IdentifierNode("x")]
    call = FunctionCallNode(IdentifierNode("abs"), original)

    @hlsl_expression_type_scope.expression_type_scope
    def render(generator, expression):
        call = expression.left
        # HLSL sometimes substitutes temporary arguments while rendering a call.
        for args, expected in (
            (original, "int"),
            ([IdentifierNode("__crossgl_argument0")], "float"),
            (original, "int"),
        ):
            call.arguments = args
            assert generator.expression_result_type(call) == expected
            assert generator.hlsl_source_expression_type(call) == expected

    render(generator, BinaryOpNode(call, "+", original[0]))
    assert call.args is original


def test_custom_call_root_does_not_open_a_scope():
    class CustomCall(FunctionCallNode):
        pass

    @hlsl_expression_type_scope.expression_type_scope
    def render(generator, _expression):
        assert generator.__dict__.get("_hlsl_expression_type_scope") is None

    render(HLSLCodeGen(), CustomCall(IdentifierNode("abs"), [IdentifierNode("x")]))
