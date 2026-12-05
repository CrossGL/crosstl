"""WGSL output types each operand of a binary chain once.

``binary_expression_type`` used to type both operands, then have ``mixed_float_common_type`` type them again, so a
left-deep chain such as ``a + b + c + ...`` took time exponential in its length: 16 mixed integer and float terms
took a minute and 2.6 million ``expression_type`` calls.
"""

import pytest

from crosstl.translator.codegen.wgsl_codegen import WGSLCodeGen
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser


def chain_shader(terms):
    # Integer conversions and float operands alternate, so every '+' meets the mixed-float rule.
    chain = " + ".join(
        ("f" if index % 2 else "float(k)") + f" * {index}.0" for index in range(terms)
    )
    return f"""shader S {{
    compute {{
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* fo;
        void main() {{
            int k = 1;
            float f = 2.0;
            fo[0] = {chain};
        }}
    }}
}}"""


def count_expression_type_calls(monkeypatch, source):
    calls = []
    original = WGSLCodeGen.expression_type

    def counted(self, expr):
        calls.append(expr)
        return original(self, expr)

    monkeypatch.setattr(WGSLCodeGen, "expression_type", counted)
    generated = WGSLCodeGen().generate(Parser(Lexer(source).get_tokens()).parse())
    return len(calls), generated


@pytest.mark.parametrize("terms", [8, 12])
def test_typing_a_binary_chain_is_polynomial_in_its_length(monkeypatch, terms):
    calls, generated = count_expression_type_calls(monkeypatch, chain_shader(terms))

    # The emitter types each level's operands, which is quadratic for a left-deep chain; the old typing made
    # 10,084 calls for 8 terms and 163,630 for 12.
    assert calls < 20 * terms * terms
    assert "fo[0] = " in generated


def test_a_long_mixed_chain_keeps_its_float_conversions(monkeypatch):
    _, generated = count_expression_type_calls(monkeypatch, chain_shader(40))

    assert "(f32(k) * 0.0) + (f * 1.0)) + (f32(k) * 2.0)" in generated
    assert "+ (f * 39.0));" in generated
    assert generated.count("f32(k)") == 20
