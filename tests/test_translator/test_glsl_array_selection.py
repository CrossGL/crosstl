"""Select scalar or vector elements without a SPIR-V 1.3 array OpSelect."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values


def glsl(tmp_path, source):
    path = tmp_path / "read.metal"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), "opengl", format_output=False)


_SOURCE = """
#include <metal_stdlib>
using namespace metal;
kernel void read_items(device int* data [[buffer(0)]]) {
    int k = data[0];
    int calls = 0;
    array<int2, 2> a = { int2(2, 5), int2(3, -7) };
    array<int2, 2> b = { int2(-1, 9), int2(8, 6) };
    array<int, 2> s = { 11, 12 }, t = { 19, 20 };
    data[1] = (calls++ == k ? a : b)[k].y;
    data[2] = (k > 0 ? s : t)[1];
    data[3] = calls;
}
"""


def test_subscripts_are_on_the_conditional_arms(tmp_path):
    code = glsl(tmp_path, _SOURCE)
    assert re.search(r"\? a\[k\] : b\[k\]", code)
    assert "? s[1] : t[1]" in code
    assert code.count("calls++") == 1


@pytest.mark.parametrize("index,expected", [(0, [5, 20]), (1, [6, 12])])
def test_original_condition_runs_once_for_either_selection(tmp_path, index, expected):
    result = kernel_values(
        tmp_path,
        _SOURCE,
        "opengl",
        [("i", [index, 71, 72, 73, 74])],
        1,
        source_options={"threadgroup_size": [1, 1, 1]},
    )
    assert result == [[index, *expected, 1, 74]]


def test_index_with_side_effects_is_not_duplicated(tmp_path):
    code = glsl(tmp_path, _SOURCE.replace(")[k].y", ")[k++].y"))
    assert code.count("k++") == 1
