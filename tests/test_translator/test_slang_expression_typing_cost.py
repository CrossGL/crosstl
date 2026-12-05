"""Slang output types each operand of a binary or unary expression once.

``generate_binary_expression`` used to type both operands for the C integer-promotion check and again for the
matrix-product check, and ``slang_promoted_operands`` typed them a third time, so a left-deep chain such as
``a[0] + a[1] + ...`` took time exponential in its length: a 14-term CUDA sum made 57,317
``expression_result_type`` calls and 18 terms took 19 seconds. A nested unary negation doubled the same way.
"""

import pytest

import crosstl
from crosstl.translator.codegen.slang_codegen import SlangCodeGen


def count_typing_calls(monkeypatch, tmp_path, name, source):
    calls = []
    original = SlangCodeGen.expression_result_type

    def counted(self, expr):
        calls.append(expr)
        return original(self, expr)

    monkeypatch.setattr(SlangCodeGen, "expression_result_type", counted)
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    generated = crosstl.translate(str(path), backend="slang")
    return len(calls), generated


def cuda_kernel(expression, element="float"):
    return (
        f'extern "C" __global__ void probe(const {element}* a, {element}* o) {{\n'
        "    unsigned int i = threadIdx.x;\n"
        f"    o[i] = {expression};\n"
        "}\n"
    )


@pytest.mark.parametrize("terms", [10, 14, 18])
def test_typing_a_cuda_sum_is_polynomial_in_its_length(monkeypatch, tmp_path, terms):
    chain = " + ".join(f"a[{index}]" for index in range(terms))
    calls, generated = count_typing_calls(
        monkeypatch, tmp_path, "sum.cu", cuda_kernel(chain)
    )

    # Generation types each level's operands, which is quadratic for a left-deep chain; the old typing made
    # 3,565 calls for 10 terms and 57,317 for 14.
    assert calls < 3 * terms * terms
    assert f"a[{terms - 2}] + a[{terms - 1}]" in generated


def test_a_narrow_integer_chain_keeps_its_promotions(monkeypatch, tmp_path):
    # CUDA promotes each short operand to int; the promotion check now reuses the operand types it computed.
    chain = " + ".join(f"a[{index}]" for index in range(16))
    calls, generated = count_typing_calls(
        monkeypatch, tmp_path, "short_sum.cu", cuda_kernel(chain, "short")
    )

    assert calls < 3 * 16 * 16
    assert "int(a[0]) + int(a[1])" in generated
    assert all(f"int(a[{index}])" in generated for index in range(16))


def test_typing_nested_negations_is_polynomial_in_their_depth(monkeypatch, tmp_path):
    depth = 16
    expression = "-(" * depth + "a[0]" + ")" * depth
    calls, generated = count_typing_calls(
        monkeypatch, tmp_path, "negate.cu", cuda_kernel(expression, "short")
    )

    assert calls < 3 * depth * depth
    # Every negation of a promoted short reads an int operand.
    assert "-(int(a[0]))" in generated or "-int(a[0])" in generated
