"""A parameter that SPIR-V output copies to a variable holds its value on every path."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

BRANCHES = """
struct Pair { float4 low; float4 high; };
__device__ float at(Pair pair, int i) { return (i & 4) ? (&pair.high.x)[i & 3] : (&pair.low.x)[i & 3]; }
struct Table { float values[4]; float scale; };
__device__ float chosen(Table t, int i) {
  if (i > 1) { return t.values[i]; }
  float sum = 0;
  for (int k = 0; k < 3; ++k) { sum += t.values[k]; }
  return sum * t.scale;
}
__global__ void k(const float* in, float* out) {
  Pair pair; pair.low = make_float4(in[0], in[1], in[2], in[3]); pair.high = make_float4(in[4], in[5], in[6], in[7]);
  Table table; table.scale = 2;
  for (int i = 0; i < 4; ++i) table.values[i] = in[i];
  for (int i = 0; i < 8; ++i) out[i] = at(pair, i);
  for (int i = 0; i < 4; ++i) out[8 + i] = chosen(table, i);
}
"""


@pytest.mark.parametrize("suffix", (".cu", ".hip"))
@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_both_branches_read_the_parameter(tmp_path, target, suffix):
    values = [float(i) for i in range(1, 9)]
    buffers = [("f", values), ("f", [0.0] * 12)]
    result = kernel_values(tmp_path, BRANCHES, target, buffers, 1, suffix)
    assert result[-1] == [*values, 12.0, 12.0, 3.0, 4.0]
