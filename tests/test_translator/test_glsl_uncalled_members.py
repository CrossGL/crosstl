"""GLSL functions that no entry point reaches and that call member functions of a structure."""

import crosstl
from tests.kernel_value_helpers import kernel_values

SOURCE = """
#include <metal_stdlib>
using namespace metal;
struct S { float v; float twice() const { return v * 2; } float half_of() const { return v / 2; } };
float unused(S s) { return s.twice(); }
float unused_too(S s) { return unused(s) + 1; }
float plain(float x) { return x + 1; }
float used(S s) { return s.half_of(); }

kernel void k(device float* out [[buffer(0)]]) { S s{4}; out[0] = used(s); }
"""


def test_functions_without_their_members_are_left_out(tmp_path):
    path = tmp_path / "uncalled.metal"
    path.write_text(SOURCE)
    code = crosstl.translate(str(path), "opengl", format_output=False)
    assert "twice" not in code and "unused" not in code
    assert "float plain(float x)" in code and "float used(S s)" in code
    assert kernel_values(tmp_path, SOURCE, "opengl", [("f", [0.0])], 1)[0] == [2]
