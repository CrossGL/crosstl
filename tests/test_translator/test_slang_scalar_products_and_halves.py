"""``mul`` of a scalar and a matrix, and half literals, of Slang sources keep their values in every target."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

SOURCE = """
StructuredBuffer<int> a : register(t0);
RWStructuredBuffer<float> o : register(u1);
[numthreads(1, 1, 1)]
void main() {
  float2x2 m = float2x2(1, 2, 3, 4);
  uint U = a[0];
  o[0] = mul(U, m)[1][0];
  o[1] = mul(m, 2.0)[0][1];
  o[2] = mul(m, m)[1][0];
  o[3] = mul(float2(U, 1), m)[1];
  o[4] = 1 / 3.0h;
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_products_and_half_literals(tmp_path, target):
    values = kernel_values(
        tmp_path,
        SOURCE,
        target,
        [("i", [3]), ("f", [0.0] * 5)],
        1,
        suffix=".slang",
        dx_layout=target == "directx",
    )[1]
    assert values == pytest.approx([9, 4, 15, 10, 0.333251953125], abs=1e-7)
