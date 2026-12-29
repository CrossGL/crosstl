"""A qualified call of a function template takes the types of its arguments, not those of the calling template."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

# The integer division rounds down, so ``ceil_div`` in ``float`` or ``half`` gives other values.
SOURCE = """#include <metal_stdlib>
using namespace metal;
namespace lib { namespace math {
template <typename T> inline T ceil_div(T a, T b) { return (a + b - 1) / b; }
template <typename T> inline T twice(T a) { return a + a; }
}}
template <typename T> T scaled(T x, int n) {
  return x * T(lib::math::ceil_div(n, 4) + lib::math::ceil_div(8, 3)) + lib::math::twice(x);
}
template <typename T, int Step>
kernel void go(const device T* s [[buffer(0)]], device T* d [[buffer(1)]], constant int& n [[buffer(2)]],
               uint i [[thread_index_in_threadgroup]]) {
  int blocks = lib::math::ceil_div(n, Step);
  for (int j = 0; j < 2; j++) { d[j] = scaled(s[j], n) + lib::math::twice(s[j]); }
  d[2] = T(blocks); d[3] = T(lib::math::ceil_div(i + 6, 4u));
}
template [[host_name("go_float")]] kernel void go<float, 4>(const device float*, device float*, constant int&, uint);
template [[host_name("go_half")]] kernel void go<half, 4>(const device half*, device half*, constant int&, uint);
template [[host_name("go_bfloat")]] kernel void go<bfloat, 4>(const device bfloat*, device bfloat*, constant int&, uint);
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_values(tmp_path, target):
    source = "\n".join(
        line
        for line in SOURCE.splitlines()
        if "go_half" not in line and "go_b" not in line
    )
    buffers = [("f", [1.0, 2.0]), ("f", [0.0] * 4), ("i", [6])]
    written = kernel_values(tmp_path, source, target, buffers, 1)[1]
    assert [*written] == [9, 18, 2, 2]


@pytest.mark.parametrize("target", ["opengl", "directx", "wgsl", "metal"])
@pytest.mark.parametrize("name", ["go_float", "go_half", "go_bfloat"])
def test_a_selected_kernel_divides_integers(tmp_path, name, target):
    path = tmp_path / "shader.metal"
    path.write_text(SOURCE, encoding="utf-8")
    [code] = crosstl.translate_entries(
        str(path), target, [name], format_output=False
    ).values()
    assert set(re.findall(r"\bceil_div_([a-z]+)", code)) == {"int", "uint"}
    kernel_type = {"go_half": "(?:half|float16)"}.get(name, name[3:])
    assert re.search(rf"\btwice_{kernel_type}", code)
