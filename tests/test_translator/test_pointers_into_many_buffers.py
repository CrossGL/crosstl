"""A pointer variable or an array of pointers that points into three or more buffers."""

import pytest

from tests.kernel_value_helpers import kernel_values

HEADER = """
#include <metal_stdlib>
using namespace metal;
kernel void k(device int* a [[buffer(0)]], device int* b [[buffer(1)]], device int* c [[buffer(2)]],
              device int* d [[buffer(3)]], device int* o [[buffer(4)]], uint i [[thread_position_in_grid]]) {
"""

BODIES = {
    "array": "device int* p[4] = {a, b, c, d}; o[i] = p[i][i];",
    "elements": (
        "device int* p[4]; p[0] = a; p[1] = b; p[2] = c; p[3] = d; o[i] = p[i][i];"
    ),
    "variable": (
        "device int* p = a; if (i == 1) p = b; if (i == 2) p = c; if (i == 3) p = d; o[i] = p[i];"
    ),
    "conditional": (
        "device int* p = i < 2 ? (i == 0 ? a : b) : (i == 2 ? c : d); o[i] = p[i];"
    ),
    "null": (
        "device int* p = nullptr; if (i == 1) p = b; if (i == 2) p = c; if (i == 3) p = d; o[i] = p ? p[i] : 10;"
    ),
    "written": "device int* p[4] = {a, b, c, d}; p[i][7] = 1; o[i] = p[i][i];",
}


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl"])
@pytest.mark.parametrize("body", BODIES)
def test_each_pointer_reaches_its_own_buffer(tmp_path, body, target):
    inputs = [("i", [10 * k + j for j in range(8)]) for k in range(1, 5)]
    source = HEADER + BODIES[body] + "\n}\n"
    values = kernel_values(tmp_path, source, target, [*inputs, ("i", [0] * 4)], 4)
    assert values[4] == [10, 21, 32, 43]
    if body == "written":
        assert [buffer[7] for buffer in values[:4]] == [1, 1, 1, 1]
