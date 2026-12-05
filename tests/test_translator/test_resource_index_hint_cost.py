"""Resource-array size inference costs time linear in the nesting depth of an expression.

The inference bounds every index and every local initializer, and ``resource_index_hint`` recursed into each operand
of an operator, at every level searching the whole operand again for vectors with component alternatives. An
initializer nested ``n`` deep then cost ``O(n**2)``. A search that finds none now covers the operands too, and none
happens at all while no vector has alternatives.
"""

from __future__ import annotations

import pytest

from crosstl.translator.ast import ArrayAccessNode, FunctionNode
from crosstl.translator.codegen import resource_array_index_alternatives as alternatives
from crosstl.translator.codegen.array_utils import evaluate_literal_int_expression
from crosstl.translator.codegen.ast_walk import walk_ast_values
from crosstl.translator.codegen.resource_arrays import (
    collect_resource_array_size_hints,
)
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser


def _shader(depth, pick):
    expression = "z"
    for _ in range(depth):
        expression = f"(0.5 + z * {expression})"
    return f"""
    shader DeepIndexHints {{
        sampler2D textures[];
        fragment {{
            vec4 main(vec2 uv, bool choose) @ gl_FragColor {{
                ivec2 pick = {pick};
                float z = uv.x;
                float r = {expression};
                return texture(textures[pick.x], uv) * r;
            }}
        }}
    }}
    """


def _name(expr):
    if isinstance(expr, str):
        return expr
    if isinstance(getattr(expr, "name", None), str):
        return expr.name
    if isinstance(expr, ArrayAccessNode):
        return _name(expr.array)
    return None


def _call_name(call):
    return _name(getattr(call, "function", None) or getattr(call, "name", None))


def _infer(monkeypatch, depth, pick):
    """The inferred size of ``textures``, and the component reads the inference looked at."""
    original = (
        alternatives.ResourceArrayIndexAlternativesMixin.expression_component_parts
    )
    count = [0]

    def counting(self, expr):
        count[0] += 1
        return original(self, expr)

    monkeypatch.setattr(
        alternatives.ResourceArrayIndexAlternativesMixin,
        "expression_component_parts",
        counting,
    )
    ast = Parser(Lexer(_shader(depth, pick)).get_tokens()).parse()
    functions = [
        node for node in walk_ast_values(ast) if isinstance(node, FunctionNode)
    ]
    global_hints, _function_hints = collect_resource_array_size_hints(
        global_arrays={"textures"},
        function_arrays={},
        functions=functions,
        walk_nodes=walk_ast_values,
        expression_name=_name,
        literal_int_value=evaluate_literal_int_expression,
        visible_literal_int_constants=lambda _function: {},
        function_call_name=_call_name,
        initial_size=0,
        format_size=str,
    )
    return global_hints["textures"], count[0]


@pytest.mark.parametrize(
    "pick, size",
    [
        # The two values of ``pick`` are alternatives, so the inference searches the initializer of ``r`` once.
        ("choose ? ivec2(0, 1) : ivec2(2, 3)", "3"),
        # No alternatives: the initializer is not searched.
        ("ivec2(1, 1)", "2"),
    ],
)
def test_inference_is_linear_in_expression_depth(monkeypatch, pick, size):
    shallow_size, shallow = _infer(monkeypatch, 12, pick)
    deep_size, deep = _infer(monkeypatch, 48, pick)
    assert shallow_size == deep_size == size
    assert shallow > 0
    # Four times the depth looks at about four times the reads; the quadratic search looked at 13 times as many.
    assert deep < 5 * shallow
