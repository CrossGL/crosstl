"""``T x`` deduces the type of the value it copies, not where the argument is or that it is constant."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

SOURCE = """
#include <metal_stdlib>
using namespace metal;
template <typename T, typename U>
T divide_up(T n, U m) { return (n + m - 1) / m; }
template <typename T>
T twice(T x) { T y = x; y += x; return y; }
template <typename T>
T total(const device T* values, uint count) {
  T sum = 0;
  for (uint i = 0; i < count; i++) sum += values[i];
  return sum;
}
kernel void run(const device int* p [[buffer(0)]], device int* o [[buffer(1)]], constant int& n [[buffer(2)]],
                constant uint& m [[buffer(3)]]) {
  o[0] = divide_up(n, 4u);
  o[1] = int(divide_up(m, 4u));
  o[2] = twice(*p);
  o[3] = twice(p[1]);
  o[4] = twice(n);
  o[5] = total(p, 3u);
}
"""


def test_metal_functions_take_plain_values(tmp_path):
    path = tmp_path / "values.metal"
    path.write_text(SOURCE, encoding="utf-8")
    output = crosstl.translate(str(path), "metal")
    helpers = output[: output.index("kernel void")]
    assert re.search(r"int divide_up_int_uint\(int n, uint m\)", helpers)
    assert re.search(r"uint divide_up_uint_uint\(uint n, uint m\)", helpers)
    assert re.search(r"int twice_int\(int x\)", helpers)
    assert re.search(r"int total_int\(const device int ?\* ?values", helpers)
    assert "constant" not in helpers
    assert helpers.count("twice") == 1


@pytest.mark.parametrize("through_metal", (False, True))
@pytest.mark.parametrize("target", ("directx", "opengl", "vulkan"))
def test_values(tmp_path, target, through_metal):
    source = SOURCE
    if through_metal:
        path = tmp_path / "first.metal"
        path.write_text(SOURCE, encoding="utf-8")
        source = crosstl.translate(str(path), "metal")
    buffers = [("i", [5, 7, 11]), ("i", [0] * 6), ("i", [9]), ("I", [13])]
    values = kernel_values(tmp_path, source, target, buffers, 1)
    assert values[1] == [3, 4, 10, 14, 18, 23]
