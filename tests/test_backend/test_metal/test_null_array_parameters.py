"""Array parameters of Metal functions that are compared with nullptr or receive it."""

import re

import pytest

import crosstl

SOURCE = """#include <metal_stdlib>
using namespace metal;
int fixed_extent(constant int* s, int index[3]) { return s[0] + index[0]; }
int locate(constant int* s, int index[3], int n) {
    int a = 0;
    for (int d = 0; d < n; d++) {
        a += s[d];
        if (index != nullptr) { a += index[d]; }
    }
    return a;
}
int forward(constant int* s, int index[3]) { return locate(s, index, 2); }
kernel void k(constant int* s [[buffer(0)]], device int* o [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    int index[3] = {1, 2, int(i)};
    o[i] = locate(s, index, 3) + forward(s, nullptr) + fixed_extent(s, index);
}
"""


def translate(tmp_path, target):
    path = tmp_path / "k.metal"
    path.write_text(SOURCE)
    return re.sub(r"\s+", " ", crosstl.translate(str(path), backend=target))


def test_metal_declares_the_pointers(tmp_path):
    text = translate(tmp_path, "metal")
    assert re.search(
        r"locate\(constant int ?\* ?s, thread int ?\* ?index, int n\)", text
    )
    assert re.search(r"forward\(constant int ?\* ?s, thread int ?\* ?index\)", text)
    assert re.search(
        r"fixed_extent\(constant int ?\* ?s, (?:thread )?int index\[3\]\)", text
    )


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "slang", "cuda"])
def test_targets_without_null_leave_the_comparison_out(tmp_path, target):
    text = translate(tmp_path, target)
    if target != "cuda":
        assert "nullptr" not in text
