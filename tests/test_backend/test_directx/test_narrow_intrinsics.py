"""Literal types in HLSL native 16-bit intrinsics with DXC's -enable-16bit-types."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

_SOURCE = """
RWStructuredBuffer<float> p : register(u0);
RWStructuredBuffer<int> i : register(u1);
[numthreads(1, 1, 1)] void main() {
    float16_t h = float16_t(p[0]);
    float x = 1.000244140625;
    int16_t n = int16_t(i[0]);
    int w = 70000;
    p[1] = max(h, 1.000244140625);
    p[2] = max(h, 1.000244140625f);
    p[3] = max(h, x);
    p[4] = lerp(h, 1.000244140625, 0.5);
    p[5] = lerp(h, 1.000244140625f, 0.5);
    p[6] = lerp(h, x, 0.5);
    p[7] = clamp(h, 1.000244140625, 2.0);
    p[8] = clamp(h, 1.000244140625f, 2.0);
    i[1] = max(n, 70000);
    i[2] = max(n, w);
    i[3] = max(n, int(70000));
    i[4] = max(n, 70000u);
    i[5] = min(70000, n);
    i[6] = min(w, n);
    uint16_t u = uint16_t(n);
    i[7] = min(u, 70000);
    i[8] = min(u, 70000u);
}
"""


def _crossgl(tmp_path, source):
    path = tmp_path / "intrinsics.hlsl"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="cgl", format_output=False)


def test_hlsl_intrinsics_convert_the_literal_or_the_typed_operand(tmp_path):
    code = _crossgl(tmp_path, _SOURCE)
    assert "max(h, float16(1.000244140625))" in code
    assert "max(float(h), 1.000244140625)" in code
    assert "mix(h, float16(1.000244140625), float16(0.5))" in code
    assert "max(n, int16(4464))" in code
    assert "max(int(n), w)" in code
    assert "min(int16(4464), n)" in code
    assert "min(u, uint16(4464))" in code
    assert "min(uint(u), 70000u)" in code


def test_a_wider_expression_retains_its_value(tmp_path):
    source = _SOURCE.replace("max(h, x)", "max(h, x * 1.0001)")
    assert "max(float(h), x * 1.0001)" in _crossgl(tmp_path, source)


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_16_bit_intrinsic_results_match_dxc(tmp_path, target):
    floats, integers = kernel_values(
        tmp_path,
        _SOURCE,
        target,
        [("f", [1.0] + [0.0] * 8), ("i", [5000] + [0] * 8)],
        1,
        ".hlsl",
    )
    # The literal rounds to 1 in half and wraps to 4464 at 16 bits. Typed float
    # and int operands retain the extra bits through the same operations.
    x = 1.000244140625
    mid = (1 + x) / 2
    assert floats == [1, 1, x, x, 1, mid, mid, 1, x]
    assert integers == [5000, 5000, 70000, 70000, 70000, 4464, 5000, 4464, 5000]
