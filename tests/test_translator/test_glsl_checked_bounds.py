"""Each GLSL pointer overflow proof uses the operands from that query."""

from collections import Counter

import pytest

from crosstl.translator.ast import (
    BinaryOpNode,
    FunctionCallNode,
    IdentifierNode,
    LiteralNode,
    PrimitiveType,
    UnaryOpNode,
)
from crosstl.translator.codegen.GLSL_codegen import GLSLCodeGen


def _literal(value):
    return LiteralNode(value, PrimitiveType("int"))


def _generator():
    generator = GLSLCodeGen()
    generator.local_variable_source_types = {"i": "int", "step": "int"}
    return generator


@pytest.mark.parametrize("strict", [False, True])
def test_a_long_offset_bounds_each_operator_once(monkeypatch, strict):
    generator = _generator()
    expression = IdentifierNode("i")
    operators = []
    for _ in range(24):
        expression = BinaryOpNode(expression, "+", _literal(1))
        operators.append(expression)
    calls = Counter()
    original = generator.glsl_private_pointer_interval

    def traced(node, *args, **kwargs):
        if isinstance(node, BinaryOpNode):
            calls[id(node)] += 1
        return original(node, *args, **kwargs)

    monkeypatch.setattr(generator, "glsl_private_pointer_interval", traced)
    assert generator.glsl_checked_private_pointer_interval(
        expression, {"i": (2, 5)}, {}, require_arithmetic_types=strict
    ) == (26, 29)
    assert calls == Counter(map(id, operators))


def test_recheck_every_intermediate_when_the_same_facts_change():
    generator = _generator()
    inner = BinaryOpNode(IdentifierNode("i"), "+", IdentifierNode("step"))
    expression = BinaryOpNode(inner, "-", IdentifierNode("step"))
    checked = generator.glsl_checked_private_pointer_interval
    facts = {"i": (5, 6)}
    constants = {"step": 3}
    assert checked(expression, facts, constants) == (5, 6)
    constants["step"] = 2**31 - 1
    assert checked(expression, facts, constants) is None
    facts["i"] = (-7, -1)
    assert checked(expression, facts, constants) == (-7, -1)


def test_a_mask_cannot_hide_an_unchecked_overflow():
    generator = _generator()
    inner = BinaryOpNode(IdentifierNode("i"), "+", _literal(1))
    expression = BinaryOpNode(inner, "&", _literal(31))
    checked = generator.glsl_checked_private_pointer_interval
    assert checked(expression, {"i": (0, 100)}, {}) == (0, 31)
    maximum = 2**31 - 1
    assert checked(expression, {"i": (maximum, maximum)}, {}) is None


def test_nested_negation_checks_the_inner_domain():
    generator = _generator()
    expression = UnaryOpNode("-", UnaryOpNode("-", IdentifierNode("i")))
    checked = generator.glsl_checked_private_pointer_interval
    assert checked(expression, {"i": (-3, 5)}, {}) == (-3, 5)
    minimum = -(2**31)
    assert checked(expression, {"i": (minimum, minimum)}, {}) is None


@pytest.mark.parametrize(
    "resolve", ["glsl_private_pointer_interval", "glsl_private_pointer_affine_interval"]
)
def test_only_single_argument_calls_need_a_scalar_cast_probe(monkeypatch, resolve):
    generator = _generator()
    interval = getattr(generator, resolve)
    original = generator.glsl_value_type_info
    probed = []

    def traced(name):
        probed.append(name)
        return original(name)

    monkeypatch.setattr(generator, "glsl_value_type_info", traced)
    facts = {"i": (1, 8)}
    i = IdentifierNode("i")
    clamp = FunctionCallNode(IdentifierNode("clamp"), [i, _literal(2), _literal(4)])
    assert interval(clamp, facts, {}) == (2, 4)
    assert "clamp" not in probed
    unknown = FunctionCallNode(IdentifierNode("opaque"), [i])
    assert interval(unknown, facts, {}) is None
    assert probed.count("opaque") == 1


@pytest.mark.parametrize(
    "resolve", ["glsl_private_pointer_interval", "glsl_private_pointer_affine_interval"]
)
def test_reclassify_casts_with_fresh_source_bounds(resolve):
    generator = _generator()
    interval = getattr(generator, resolve)
    expression = FunctionCallNode(IdentifierNode("uint"), [IdentifierNode("i")])
    facts = {"i": (0, 42)}
    assert interval(expression, facts, {}) == (0, 42)
    facts["i"] = (-1, 42)
    assert interval(expression, facts, {}) is None
