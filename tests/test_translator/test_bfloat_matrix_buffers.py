"""Buffers of Metal's bfloat matrices."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

SOURCE = """
#include <metal_stdlib>
using namespace metal;
typedef matrix<bfloat, 4, 4> bfloat4x4;

template <typename M> void copy(device const bfloat4x4* from, short at, thread M& to) {
  to = (M)(from[at]);
}
template <typename M> void copy_first(device const bfloat4x4* from, thread M& to) { to = (M)(*from); }

kernel void run(device bfloat4x4* m [[buffer(0)]], device float* o [[buffer(1)]],
                device const float* x [[buffer(2)]]) {
  bfloat4x4 local;
  for (int c = 0; c < 4; c++) {
    for (int r = 0; r < 4; r++) { local[c][r] = bfloat(x[4 * c + r]); }
  }
  m[0] = local;
  m[1] = m[0];
  m[1][2] = local[0];
  m[1][3][1] = bfloat(9.0f);
  o[0] = float(m[1][2][3]);
  o[1] = float(m[1][3][1]);
  o[2] = float(m[0][1].y);
  bfloat4x4 whole;
  copy(m, 1, whole);
  o[3] = float(whole[1][3]);
  float4x4 numbers;
  copy_first(m + 1, numbers);
  o[4] = dot(numbers[3], float4(1.0f));
  HALVES
}
"""

HALVES = """
  half4x4 halves;
  copy(m, 1, halves);
  o[5] = halves[0][2];
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_whole_and_partial_reads_and_writes(tmp_path, target):
    x = tuple(float(n + 1) for n in range(16))
    # Rust's half matrices are refused.
    halves = HALVES if target != "rust" else "o[5] = 3.0f;"
    buffers = [("f", (0.0,) * 32), ("f", (0.0,) * 6), ("f", x)]

    values = kernel_values(
        tmp_path, SOURCE.replace("HALVES", halves), target, buffers, 1
    )

    assert values[1] == [4.0, 9.0, 6.0, 8.0, 13.0 + 9.0 + 15.0 + 16.0, 3.0]


def test_rust_writes_the_array_inside_the_buffer_element(tmp_path):
    source = tmp_path / "copy.metal"
    source.write_text(SOURCE.replace("HALVES", ""))
    rust = crosstl.translate(str(source), backend="rust")
    assert "m[0].elements = local;" in rust
    assert "m[1].elements = m[0].elements;" in rust
