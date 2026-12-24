"""Deeply nested expressions parse up to a fixed depth and are refused beyond it.

The CUDA and HIP importers parenthesize every binary operation, so a 120-term sum reaches the CrossGL parser 120
parentheses deep. The recursive-descent parser took about 18 Python frames per level and failed with a
RecursionError at about 55 levels on every target. Precedence climbing takes about nine, the outermost expression
raises the recursion limit for ``MAX_EXPRESSION_NESTING`` levels, and deeper input is a ``CrossGLSyntaxError``.
"""

from __future__ import annotations

import sys

import pytest

import crosstl
from crosstl.translator.ast import (
    BinaryOpNode,
    BlockNode,
    FunctionNode,
    IdentifierNode,
    ShaderNode,
)
from crosstl.translator.codegen.reference_aliases import lower_reference_aliases
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import CrossGLFunctionBodyParseError, Parser
from crosstl.translator.parsing.operator_expressions import MAX_EXPRESSION_NESTING
from crosstl.translator.refusals import CrossGLSyntaxError


def _program(expression):
    return f"""
shader Nesting {{
    compute {{
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        RWStructuredBuffer<float> data;
        void main() {{
            float x = data[0];
            data[1] = {expression};
        }}
    }}
}}
"""


def _parse(source):
    return Parser(Lexer(source).get_tokens()).parse()


def _stored_value(ast):
    (stage,) = ast.stages.values()
    return stage.entry_point.body.statements[1].expression.value


def _parenthesized_sum(terms):
    expression = "x"
    for _ in range(terms - 1):
        expression = f"({expression} + x)"
    return expression


def _depth(node):
    depth = 0
    while isinstance(node, BinaryOpNode):
        depth += 1
        node = node.left
    return depth


def test_nesting_up_to_the_limit_parses_and_restores_the_recursion_limit():
    limit = sys.getrecursionlimit()
    # The assignment value is one level and every parenthesized operand one more.
    ast = _parse(_program(_parenthesized_sum(MAX_EXPRESSION_NESTING - 1)))
    assert sys.getrecursionlimit() == limit
    assert _depth(_stored_value(ast)) == MAX_EXPRESSION_NESTING - 2


@pytest.mark.parametrize(
    "expression",
    (
        _parenthesized_sum(MAX_EXPRESSION_NESTING + 2),
        "- " * (MAX_EXPRESSION_NESTING + 2) + "x",
        "f(" * (MAX_EXPRESSION_NESTING + 2) + "x" + ")" * (MAX_EXPRESSION_NESTING + 2),
    ),
    ids=("parentheses", "prefix-operators", "call-arguments"),
)
def test_nesting_beyond_the_limit_is_a_syntax_error(expression):
    limit = sys.getrecursionlimit()
    # A function body reports the parser's error as the reason it cannot be read.
    with pytest.raises(
        (CrossGLSyntaxError, CrossGLFunctionBodyParseError),
        match="expression nested more than 256 levels deep",
    ):
        _parse(_program(expression))
    assert sys.getrecursionlimit() == limit


def test_operator_precedence_and_associativity_are_unchanged():
    source = _program("x - x - x * x / x % x << x + x < x == x & x ^ x | x && x || x")
    store = _stored_value(_parse(source))

    def spell(node):
        if isinstance(node, BinaryOpNode):
            return f"({spell(node.left)} {node.op} {spell(node.right)})"
        return "x"

    # C's levels, each left-associative: * / %, + -, <<, <, ==, &, ^, |, &&, ||.
    expected = "(((x - x) - (((x * x) / x) % x)) << (x + x))"
    for operator in ("<", "==", "&", "^", "|", "&&", "||"):
        expected = f"({expected} {operator} x)"
    assert spell(store) == expected


CUDA_SUM = """\
extern "C" __global__ void probe(const float* a, float* o) {{
    unsigned int i = threadIdx.x;
    o[i] = {terms};
}}
"""


@pytest.mark.parametrize(
    "backend", ("opengl", "directx", "metal", "vulkan", "cuda", "hip")
)
def test_cuda_sum_of_120_terms_translates(tmp_path, backend):
    path = tmp_path / "sum.cu"
    path.write_text(
        CUDA_SUM.format(terms=" + ".join(f"a[{k}]" for k in range(120))),
        encoding="utf-8",
    )
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    assert code


def test_reference_alias_lowering_skips_programs_without_aliasable_calls():
    # A 2,000-deep chain is far beyond the default recursion limit for a recursive rewrite.
    value = IdentifierNode("x")
    for _ in range(2000):
        value = BinaryOpNode(value, "+", IdentifierNode("x"))
    function = FunctionNode("main", "void", [], BlockNode([value]))
    shader = ShaderNode("main", None, functions=[function])
    assert lower_reference_aliases(shader, copy=False) is shader
    assert shader.functions[0].body.statements[0] is value
