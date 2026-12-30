"""Defaults of SPIR-V specialization constants that are constant expressions and not plain literals."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

SOURCE = """#version 450
layout(local_size_x = 1) in;
const int N = 4;
layout(constant_id = 0) const int a = int(3);
layout(constant_id = 1) const int b = -3;
layout(constant_id = 2) const float c = float(2);
layout(constant_id = 3) const bool d = bool(1);
layout(constant_id = 4) const uint e = uint(N * 2 + 1);
layout(constant_id = 5) const float f = -1.5 * 2.0;
layout(constant_id = 6) const bool g = N > 5;
layout(constant_id = 7) const int h = N > 3 ? 7 : 8;
layout(std430, binding = 0) buffer Data { float o[]; };
void main() {
    o[0] = float(a); o[1] = float(b); o[2] = c; o[3] = d ? 1.0 : 0.0; o[4] = float(e); o[5] = f;
    o[6] = g ? 1.0 : 0.0; o[7] = float(h);
}
"""


def test_the_defaults_are_evaluated(tmp_path):
    (values,) = kernel_values(
        tmp_path, SOURCE, "vulkan", [("f", [9.0] * 8)], 1, suffix=".comp"
    )
    assert values == [3, -3, 2, 1, 9, -3, 0, 7]


def test_each_constant_keeps_its_id(tmp_path):
    path = tmp_path / "shader.comp"
    path.write_text(SOURCE)
    code = crosstl.translate(str(path), backend="vulkan", format_output=False)
    assert sorted(map(int, re.findall(r" SpecId (\d+)", code))) == list(range(8))
    assert len(re.findall(r"= OpSpecConstant(?:True|False)? ", code)) == 8


def test_a_default_that_is_no_constant_is_refused(tmp_path):
    path = tmp_path / "shader.cgl"
    path.write_text("""
shader S {
  constant int first @constant_id(0) = 2;
  constant int second @constant_id(1) = first;
  RWStructuredBuffer<int> o @buffer(0);
  compute { layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in; void main() { o[0] = second; } }
}
""")
    with pytest.raises(Exception, match="second requires a default"):
        crosstl.translate(str(path), backend="vulkan", format_output=False)
