"""HLSL output types an operator expression once per node while it generates it.

Generating ``c32 + z * (c31 + z * (... c0))`` typed the whole operator tree again at every level, so the time grew
with the square of the expression's depth.
"""

from __future__ import annotations

import inspect
import sys

import pytest

import crosstl
from crosstl.translator.codegen import hlsl_expression_type_scope
from crosstl.translator.codegen.directx_codegen import HLSLCodeGen


def _horner(depth):
    expr = "c0"
    for k in range(1, depth + 1):
        expr = f"(c{k} + z * {expr})"
    constants = "\n".join(
        f"                float c{k} = float({k}) * 0.5;" for k in range(depth + 1)
    )
    return f"""
    shader Horner {{
        compute {{
            layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
            buffer float* data;
            void main() {{
                uint i = gl_GlobalInvocationID.x;
                float z = data[i];
{constants}
                data[i] = {expr};
            }}
        }}
    }}
    """


ASSIGNMENT = """
shader Assign {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer int* data;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            int a = data[i];
            int b = (a += 3) * a + (a = 2) - a;
            data[i] = b + a;
        }
    }
}
"""

MIXED = """
shader Mixed {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* data;
        float scale(float x, int k) { return x * float(k); }
        void main() {
            uint i = gl_GlobalInvocationID.x;
            float x = data[i];
            int k = int(i) + 1;
            vec2 v = vec2(x, -x) * (x > 0.0 ? 2.0 : 0.5);
            data[i] = scale(v.x + v.y * x, k) + float(k * k - 1) / (x * x + 1.0);
        }
    }
}
"""


def _evaluations(source):
    """Generated HLSL and the number of times ``expression_result_type``'s own body ran."""
    body = inspect.unwrap(HLSLCodeGen.expression_result_type).__code__
    count = 0

    def profile(frame, event, _arg):
        nonlocal count
        if event == "call" and frame.f_code is body:
            count += 1

    ast = crosstl.translator.parse(source)
    sys.setprofile(profile)
    try:
        code = HLSLCodeGen().generate(ast)
    finally:
        sys.setprofile(None)
    return code, count


def test_typing_is_linear_in_the_expression_depth():
    _code16, count16 = _evaluations(_horner(16))
    _code32, count32 = _evaluations(_horner(32))
    # Quadratic typing gives about 4x the evaluations for twice the depth.
    assert count32 <= 2.5 * count16, (count16, count32)


@pytest.mark.parametrize(
    "source",
    [_horner(12), ASSIGNMENT, MIXED],
    ids=["horner", "assignment", "mixed"],
)
def test_output_is_the_output_without_the_scope(monkeypatch, source):
    with_scope = HLSLCodeGen().generate(crosstl.translator.parse(source))
    monkeypatch.setattr(hlsl_expression_type_scope, "_OPERATOR_NODES", ())
    without_scope = HLSLCodeGen().generate(crosstl.translator.parse(source))
    assert with_scope == without_scope


def test_no_scope_outlives_the_generation():
    generator = HLSLCodeGen()
    generator.generate(crosstl.translator.parse(_horner(4)))
    assert generator.__dict__.get("_hlsl_expression_type_scope") is None
