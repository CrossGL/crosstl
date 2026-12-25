"""Pointers that hold ``nullptr`` or ``NULL`` (MSL inherits both from C++)."""

import re

import pytest

import crosstl

SOURCE = """#include <metal_stdlib>
using namespace metal;
struct View { device const int* rows; };
int first(device const int* p) { return p != nullptr ? p[0] : 7; }
kernel void run(device const int* rows [[buffer(0)]], device int* o [[buffer(1)]], constant uint& n [[buffer(2)]],
                uint i [[thread_position_in_grid]]) {
    device const int* a = nullptr;
    device const int* b = NULL;
    View v;
    v.rows = nullptr;
    if (n > 2) { a = rows + 1; }
    if (n > 3) { a = NULL; b = rows + i; v.rows = rows; }
    o[i] = first(a) + first(nullptr) + first(b) + first(v.rows);
}
"""


@pytest.fixture
def kernel(tmp_path):
    path = tmp_path / "kernel.metal"
    path.write_text(SOURCE, encoding="utf-8")
    return str(path)


def test_metal_output_stores_the_null_pointer_itself(kernel):
    text = crosstl.translate(kernel, "metal", format_output=False)
    assert "&nullptr" not in text and "NULL" not in text
    assert len(re.findall(r"\b(?:a|b|v\.rows) = nullptr;", text)) == 4


@pytest.mark.parametrize("value", ["nullptr", "NULL"])
@pytest.mark.parametrize("target", ["opengl", "wgsl"])
def test_other_targets_follow_a_pointer_that_starts_as_null(tmp_path, target, value):
    path = tmp_path / "kernel.metal"
    path.write_text(
        "#include <metal_stdlib>\nusing namespace metal;\n"
        "kernel void run(device const int* rows [[buffer(0)]], device int* o [[buffer(1)]],\n"
        "                constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
        f"    device const int* p = {value};\n"
        "    if (n > 2) { p = rows + 1; }\n"
        "    if (n > 2) { o[i] = p[i]; }\n"
        "}\n",
        encoding="utf-8",
    )
    text = crosstl.translate(str(path), target, format_output=False)
    assert "nullptr" not in text and "NULL" not in text
