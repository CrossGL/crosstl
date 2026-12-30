"""A member function that no stage reaches is left out of GLSL, and so is a function that calls it."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

SOURCE = """#include <metal_stdlib>
using namespace metal;
struct S { int v; void add(const thread S& o) thread { v += o.v; v += o.v; } };
S sum(thread S& a, const thread S& b) { a.add(b); return a; }
S twice(thread S& a, const thread S& b) { sum(a, b); return sum(a, b); }
float unrelated(float x) { return x + 1.0f; }
kernel void run(device float* o [[buffer(0)]]) {
    S s; s.v = 1;
    o[0] = float(sum(s, s).v);
}
"""


def test_a_call_with_one_object_for_both_parameters(tmp_path):
    # The kernel calls a copy of ``sum`` for shared references, so nothing reaches ``sum`` itself or ``S::add``.
    assert kernel_values(tmp_path, SOURCE, "opengl", [("f", [0.0])], 1) == [[4.0]]


def test_functions_without_member_calls_stay(tmp_path):
    path = tmp_path / "kernel.metal"
    path.write_text(SOURCE)
    code = crosstl.translate(str(path), backend="opengl", format_output=False)
    assert "float unrelated(float x)" in code
    assert "S twice(" not in code


@pytest.mark.parametrize("before", ["S twice(", "float unrelated("])
def test_skipped_caller_keeps_an_independent_overload(tmp_path, before):
    overload = "float twice(float x) { return x * 2.0f; }"
    source = SOURCE.replace(before, overload + "\n" + before)
    assert kernel_values(tmp_path, source, "opengl", [("f", [0.0])], 1) == [[4.0]]
    code = crosstl.translate(
        str(tmp_path / "kernel.metal"), backend="opengl", format_output=False
    )
    assert "S twice(" not in code
    assert "float twice(float x)" in code
