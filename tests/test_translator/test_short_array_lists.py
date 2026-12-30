"""A list with fewer values than its array, assigned to it: the other elements become zero, as in C++."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

SOURCE = """
shader lists {
  struct Pair { int a; float b; };
  struct Record { int x[4]; float2 y[2]; int z[2][3]; Pair p[2]; };
  RWStructuredBuffer<int> o @binding(0);
  RWStructuredBuffer<int> given @binding(1);
  compute {
    layout(local_size_x = 1) in;
    void main() {
      Record s;
      for (int i = 0; i < 4; ++i) { s.x[i] = 50 + i; }
      s.p[1].a = 60;
      s.z[0][2] = 70;
      s.x = {given[0]};
      s.y = {};
      s.z = {{1, given[1]}};
      s.p = {};
      o[0] = s.x[0]; o[1] = s.x[3]; o[2] = s.z[0][1]; o[3] = s.z[0][2]; o[4] = s.z[1][1];
      o[5] = s.p[1].a; o[6] = int(s.y[1].x);
    }
  }
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_the_other_elements_become_zero(tmp_path, target):
    buffers = [("i", [-1] * 7), ("i", [7, 8])]
    out = kernel_values(tmp_path, SOURCE, target, buffers, 1, suffix=".cgl")[0]
    assert out == [7, 0, 8, 0, 0, 0, 0]


def test_metal_assigns_every_element(tmp_path):
    path = tmp_path / "lists.cgl"
    path.write_text(SOURCE)
    code = crosstl.translate(str(path), backend="metal", format_output=False)
    written = set(re.findall(r"s\.(\w+(?:\[\d+\])+) = ", code))
    assert {f"x[{i}]" for i in range(4)} <= written
    assert {f"z[{i}][{j}]" for i in range(2) for j in range(3)} <= written
    assert {"y[0]", "y[1]", "p[0]", "p[1]"} <= written
