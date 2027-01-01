"""A built-in operator can share operand types until it starts rendering them."""

import weakref

import pytest

from crosstl.backend.Metal.MetalAst import BinaryOpNode, VariableNode
from crosstl.backend.Metal.MetalCrossGLCodeGen import (
    MetalSourceOverloadResolutionError,
    MetalToCrossGLConverter,
)


def test_operand_lookups_are_shared_only_until_rendering(monkeypatch):
    converter = MetalToCrossGLConverter()
    converter.current_variable_types.update(x="float", y="float")
    expression = BinaryOpNode(VariableNode(None, "x"), "+", VariableNode(None, "y"))
    visits = []
    render = converter.generate_binary_operand

    def lookup(name):
        visits.append(name)
        return None

    def emit(*args):
        visits.append("render")
        # A type read while rendering must see the current scope.
        converter.current_variable_types["x"] = "bool"
        return render(*args)

    monkeypatch.setattr(converter, "current_constructor_member_type", lookup)
    monkeypatch.setattr(converter, "generate_binary_operand", emit)
    assert converter.generate_expression(expression) == "int(x) + y"
    assert visits[:3] == ["x", "y", "render"]


def test_operand_types_are_fresh_after_success_and_after_a_refusal():
    converter = MetalToCrossGLConverter()
    converter.current_variable_types.update(x="float", y="float")
    converter.struct_member_types["Pair"] = {"v": "float"}
    converter.user_function_overloads_by_name = {}
    expression = BinaryOpNode(VariableNode(None, "x"), "+", VariableNode(None, "y"))
    assert converter.generate_expression(expression) == "x + y"
    converter.current_variable_types["x"] = "Pair"
    with pytest.raises(
        MetalSourceOverloadResolutionError, match="no built-in operators"
    ):
        converter.generate_expression(expression)
    converter.current_variable_types["x"] = "bool"
    assert converter.generate_expression(expression) == "int(x) + y"


def test_the_same_addition_follows_matrix_and_wide_vector_bindings():
    converter = MetalToCrossGLConverter()
    converter.user_function_names = set()
    expression = BinaryOpNode("x", "+", "y")
    matrix = "simdgroup_matrix<float, 8, 8>"
    converter.current_variable_types.update(x=matrix, y=matrix)
    assert converter.generate_expression(expression) == "cooperative_matrix_add(x, y)"
    converter.type_aliases["Eight"] = "vec<float, 8>"
    converter.current_variable_types.update(x="Eight", y="Eight")
    assert (
        converter.generate_expression(expression)
        == "CrossGLMetalVector_float_8_add_vector_vector(x, y)"
    )
    converter.type_aliases["Eight"] = "float"
    assert converter.generate_expression(expression) == "x + y"


def test_binary_type_checks_release_their_operands():
    converter = MetalToCrossGLConverter()
    converter.current_variable_types.update(x="float")
    operand = VariableNode(None, "x")
    seen = weakref.ref(operand)
    assert converter.generate_expression(BinaryOpNode(operand, "+", operand)) == "x + x"
    del operand
    assert seen() is None
