"""Slang output leaves out the generic form of a structure, whose type parameters it would not declare."""

import crosstl
from tools.coverage import validators

SOURCE = """#include <metal_stdlib>
using namespace metal;
template <typename T, int N> struct Unused { T v[N]; };
template <typename T, int N> struct Lane { T v[N]; };
struct Both { Lane<float, 3> lane; float w = INFINITY; };
kernel void k(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    Lane<float, 2> pair; pair.v[0] = 1; pair.v[1] = -INFINITY;
    Both both; both.lane.v[2] = 3; o[i] = pair.v[i & 1] + both.lane.v[2] + both.w;
}"""


def test_only_the_structures_of_concrete_types_are_written(tmp_path):
    path = tmp_path / "lanes.metal"
    path.write_text(SOURCE)
    code = crosstl.translate(str(path), backend="slang", format_output=False)
    assert "Unused" not in code and "T v" not in code, code
    assert "INFINITY" not in code, code
    if validators.available("slang"):
        verdict = validators.validate("slang", code, "compute")
        assert verdict.accepted, verdict.log
