"""One four-component vector can span both columns of a 2x2 matrix."""

import pytest

import crosstl
from tests.kernel_value_helpers import run_code
from tools.coverage import validators

PROGRAM = """StructuredBuffer<float> a : register(t0);
RWStructuredBuffer<float> o : register(u1);
float4 components(float first) {
    o[4] += 1.0;
    return float4(first, 5.0, -7.0, 11.0);
}
[numthreads(1, 1, 1)] void main() {
    float4 values = float4(a[0], 5.0, -7.0, 11.0);
    float2x2 m = float2x2(ARG);
    o[0] = m[0][0];
    o[1] = m[0][1];
    o[2] = m[1][0];
    o[3] = m[1][1];
}
"""
ARGUMENTS = ["values", "components(a[0])", "int4(int(a[0]), 5, -7, 11)"]


def _translate(tmp_path, target, argument):
    path = tmp_path / "matrix.hlsl"
    path.write_text(PROGRAM.replace("ARG", argument))
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", ["cuda", "hip", "wgsl"])
@pytest.mark.parametrize("argument", ARGUMENTS)
def test_vector_supplies_both_columns(tmp_path, target, argument):
    code = _translate(tmp_path, target, argument)
    assert "cgl_rule_matrix_make_f2x2_" in code
    if argument.startswith("components"):
        assert code.count("components(") == 2  # declaration and a single call
    if validators.available(target):
        verdict = validators.validate(target, code, "compute")
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize("argument", ARGUMENTS)
def test_hlsl_to_wgsl_preserves_order_and_evaluates_the_vector_once(tmp_path, argument):
    code = _translate(tmp_path, "wgsl", argument)
    buffers = [("f", [3.0]), ("f", [0.0] * 5 + [-41.0])]
    values = run_code(tmp_path, "wgsl", code, buffers, 1)[1]
    calls = 1 if argument.startswith("components") else 0
    assert list(values) == [3, 5, -7, 11, calls, -41]
