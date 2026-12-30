"""Source types stay available through conversion of one expression."""

from collections import Counter

import pytest

from crosstl.translator.ast import (
    ArrayAccessNode,
    BinaryOpNode,
    FunctionCallNode,
    IdentifierNode,
    LiteralNode,
    PrimitiveType,
)
from crosstl.translator.codegen.GLSL_codegen import GLSLCodeGen
from crosstl.translator.codegen.glsl_expression_type_cache import (
    glsl_expression_type_scope,
)


def _generator(profile=None):
    generator = GLSLCodeGen(target_profile=profile)
    names = {"i": "int", "x": "int", "y": "int", "arr": "int[8]"}
    generator.local_variable_types = dict(names)
    generator.local_variable_source_types = names
    return generator


def _int(value):
    return LiteralNode(value, PrimitiveType("int"))


def _sum():
    return BinaryOpNode(IdentifierNode("x"), "+", IdentifierNode("y"))


@pytest.mark.parametrize("profile", [None, "gles"])
@pytest.mark.parametrize("form", ["subscript", "binary", "call"])
def test_one_type_query_per_node_through_conversion(monkeypatch, profile, form):
    generator = _generator(profile)
    original = generator.glsl_source_expression_type_uncached
    calls = Counter()

    def typed(expr):
        calls[id(expr)] += 1
        return original(expr)

    monkeypatch.setattr(generator, "glsl_source_expression_type_uncached", typed)
    if form == "subscript":
        index = BinaryOpNode(IdentifierNode("i"), "+", _int(1))
        expr = ArrayAccessNode(IdentifierNode("arr"), index)
        assert generator.generate_expression(expr) == "arr[(i + 1)]"
    else:
        expr = BinaryOpNode(_sum(), "*", _int(3))
        expected = "float(((x + y) * 3))"
        if form == "call":
            expr = FunctionCallNode(IdentifierNode("max"), [expr, IdentifierNode("x")])
            expected = "float(max(((x + y) * 3), x))"
        assert generator.generate_expression_with_expected(expr, "float") == expected
    assert calls and max(calls.values()) == 1


def test_same_tree_uses_the_current_declarations():
    generator = _generator()
    expr = _sum()

    def render():
        return generator.generate_expression_with_expected(expr, "float")

    with glsl_expression_type_scope(generator):
        assert render() == "float((x + y))"
        with generator.glsl_lexical_source_type_scope({"x": "float", "y": "float"}):
            assert render() == "(x + y)"
        assert render() == "float((x + y))"
    generator.local_variable_source_types.update(x="float", y="float")
    generator.local_variable_types.update(x="float", y="float")
    assert render() == "(x + y)"


def test_failed_conversion_releases_the_types_and_expected_result(monkeypatch):
    generator = _generator()
    expr = _sum()
    generator.current_expression_expected_type = "uint"

    def fail(*args):
        raise ValueError("conversion refused")

    with monkeypatch.context() as patch:
        patch.setattr(generator, "glsl_expected_type_conversion", fail)
        with pytest.raises(ValueError, match="conversion refused"):
            generator.generate_expression_with_expected(expr, "float")
    assert generator.current_expression_expected_type == "uint"
    cache = generator._glsl_expression_type_cache
    assert cache.depth == 0 and not cache.entries
    generator.local_variable_source_types.update(x="float", y="float")
    generator.local_variable_types.update(x="float", y="float")
    assert generator.generate_expression_with_expected(expr, "float") == "(x + y)"
