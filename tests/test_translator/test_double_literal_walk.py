"""HLSL rounds suffixed literals in a double context, including under signs and conditionals."""

import struct

import pytest

from crosstl.translator import ast as A
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from crosstl.translator.semantics.double_literals import (
    round_suffixed_double_literals,
    type_double_literals,
)
from crosstl.translator.semantics.hub_types import TypeScope


def _program(expr):
    code = f"""shader Values {{
    double evaluate(double x, bool flag) {{ return {expr}; }}
    }}"""
    return Parser(Lexer(code).tokens).parse()


def _values(program):
    return [
        node
        for node in program.walk()
        if isinstance(node, A.LiteralNode) and isinstance(node.value, float)
    ]


def test_hlsl_looks_up_a_sum_once_when_only_the_last_operand_needs_rounding(
    monkeypatch,
):
    # Only the final operation has a literal that HLSL might need rounded.
    terms = 64
    program = _program(" + ".join(["x"] * terms + ["0.1f"]))
    infer = TypeScope.infer
    count = 0

    def counted(self, expr):
        nonlocal count
        count += 1
        return infer(self, expr)

    monkeypatch.setattr(TypeScope, "infer", counted)
    round_suffixed_double_literals(program, "directx")
    assert _values(program)[0].value == _binary32(0.1)
    # Allow a second pass over the sum, but not one per operator.
    assert count <= 4 * terms


def _binary32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


@pytest.mark.parametrize(
    "expr",
    [
        "x + 0.1f",
        "-(+0.1f) * x",
        "max(x, 0.1f)",
        "flag ? x : -0.1f",
        "x + (flag ? 0.1f : 0.2)",
        "x - (flag ? (flag ? 0.1f : 0.2) : 0.3)",
        "x * -(flag ? 0.1f : 0.2)",
        "x + (0.1f + x)",
    ],
)
def test_hlsl_rounding_under_operators_and_calls(expr):
    program = _program(expr)
    literals = _values(program)
    (rounded,) = (
        x for x in literals if x.get_annotation(A.FLOAT_LITERAL_SUFFIX) is not None
    )
    untouched = [(x, x.value) for x in literals if x is not rounded]
    assert rounded.value == 0.1
    round_suffixed_double_literals(program, "vulkan")
    assert rounded.value == 0.1
    round_suffixed_double_literals(program, "directx")
    assert rounded.value == _binary32(0.1)
    assert all(x.value == original for x, original in untouched)


def test_unsuffixed_literal_can_still_take_the_type_of_its_neighbour():
    program = _program("x + 0.1")
    round_suffixed_double_literals(program, "directx")
    type_double_literals(program)
    (literal,) = _values(program)
    assert literal.value == 0.1
    assert literal.literal_type.name == "double"


@pytest.mark.parametrize("expr", ["0.1f + 0.2f", "x + (0.1f + 0.2f)", "x + 0.1"])
def test_an_intermediate_sum_does_not_take_its_type_from_the_context(expr):
    program = _program(expr)
    before = [x.value for x in _values(program)]
    round_suffixed_double_literals(program, "directx")
    assert [x.value for x in _values(program)] == before
