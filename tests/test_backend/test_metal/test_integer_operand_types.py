"""Builtin integer arithmetic can use the usual conversions immediately."""

import pytest

from crosstl.backend.Metal.MetalAst import BinaryOpNode
from crosstl.backend.Metal.MetalCrossGLCodeGen import MetalToCrossGLConverter


@pytest.mark.parametrize(
    "left,operator,right,expected",
    [
        ("short", "*", "ushort", "int"),
        ("int", "+", "uint", "uint"),
        ("uint", "-", "int64_t", "int64_t"),
        ("uint64_t", "/", "int32_t", "uint64_t"),
        ("bool", "&", "bool", "int"),
    ],
)
def test_builtin_integer_operands_skip_vector_queries(
    monkeypatch, left, operator, right, expected
):
    converter = MetalToCrossGLConverter()
    converter.current_variable_types.update(lhs=left, rhs=right)

    def unexpected(*args):
        pytest.fail("plain integer operands cannot be wide vectors")

    monkeypatch.setattr(converter, "wide_vector_type_info", unexpected)
    expression = BinaryOpNode("lhs", operator, "rhs")
    assert converter.expression_metal_type(expression) == expected


def test_integer_spelling_can_be_rebound_between_queries():
    converter = MetalToCrossGLConverter()
    converter.current_variable_types.update(lhs="int32_t", rhs="int32_t")
    expression = BinaryOpNode("lhs", "+", "rhs")
    assert converter.expression_metal_type(expression) == "int"
    converter.type_aliases["int32_t"] = "float4"
    assert converter.expression_metal_type(expression) == "float4"
    converter.type_aliases.clear()
    converter.template_type_bindings.append({"int32_t": "uint2"})
    assert converter.expression_metal_type(expression) == "uint2"
    converter.template_type_bindings.clear()
    converter.template_value_bindings.append({"int32_t": "short4"})
    # The components of two vectors are not promoted to ``int``.
    assert converter.expression_metal_type(expression) == "short4"
    converter.template_value_bindings.clear()
    converter.metal_enum_arithmetic_types["int32_t"] = "ulong"
    assert converter.expression_metal_type(expression) == "uint64_t"
