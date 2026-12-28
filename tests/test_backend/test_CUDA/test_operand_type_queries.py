"""Operand type queries shared by the CUDA and HIP importers."""

from types import SimpleNamespace

import pytest

from crosstl.backend.common_ast import (
    BinaryOpNode,
    FunctionNode,
    StructNode,
    UnaryOpNode,
    VariableNode,
)
from crosstl.backend.CUDA.template_instances import TypeReader


class CountingReader(TypeReader):
    queries = 0

    def type_of(self, node, caller):
        self.queries += 1
        return super().type_of(node, caller)


@pytest.mark.parametrize("unary", [False, True])
def test_nested_operators_read_each_operand_once(unary):
    types = CountingReader(SimpleNamespace(structs=[StructNode("Pair", [])]))
    expr = "1"
    depth = 10
    for _ in range(depth):
        expr = UnaryOpNode("-", expr) if unary else BinaryOpNode(expr, "+", "1")
    assert types.type_of(expr, None) == "int"
    assert types.queries == 1 + depth * (1 if unary else 2)


def test_a_later_query_observes_rewritten_declarations_and_record_overloads():
    record = StructNode("Pair", [])
    record.methods = [
        FunctionNode("float", "operator+", [VariableNode("int", "n")], []),
        FunctionNode("double", "operator-", [], []),
    ]
    types = CountingReader(SimpleNamespace(structs=[record]))
    value = VariableNode("int", "x")
    caller = FunctionNode("void", "run", [], [value])
    addition = BinaryOpNode("x", "+", "1")
    negative = UnaryOpNode("-", "x")
    assert types.type_of(addition, caller) == "int"
    assert types.type_of(negative, caller) == "int"
    value.vtype = "Pair"
    assert types.type_of(addition, caller) == "float"
    assert types.type_of(negative, caller) == "double"
    value.vtype = "int *"
    assert types.type_of(addition, caller) == "int *"
    assert types.type_of(UnaryOpNode("*", "x"), caller) == "int"
