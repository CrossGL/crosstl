"""Enumeration constants of OpenCL C in initializers and ``select``, and arrays that OpenCL C output copies."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
from tools.coverage import validators

SOURCE = """
typedef enum { EMPTY, SPHERE = 3, BOX } Shape;
typedef struct { float distance; Shape shape; } Hit;
Hit nearer(Hit a, Hit b) { return a.distance < b.distance ? a : b; }
__kernel void trace(__global float* o, __global int* s) {
    Hit hit = nearer((Hit){o[0], SPHERE}, (Hit){o[1], BOX});
    hit = nearer(hit, (Hit){9.0f});
    o[2] = hit.distance;
    s[0] = hit.shape;
    s[1] = select(EMPTY, BOX, s[2] > 1);
}
"""


@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl"])
def test_constants_in_initializers_and_selections(tmp_path, target):
    floats, integers = kernel_values(
        tmp_path,
        SOURCE,
        target,
        [("f", [5, 2, 0]), ("i", [0, 0, 7])],
        1,
        suffix=".cl",
    )
    assert floats == [5, 2, 2]
    assert integers == [4, 4, 7]


def test_an_array_member_is_initialized_from_an_array(tmp_path):
    path = tmp_path / "kernel.metal"
    path.write_text(
        "#include <metal_stdlib>\nusing namespace metal;\n"
        "struct Row { array<float, 3> cells; float sum; };\n"
        "kernel void k(device float* o [[buffer(0)]]) {\n"
        "    array<float, 3> cells = {o[0], o[1], o[2]};\n"
        "    Row row = {cells, 1.0f};\n"
        "    o[0] = row.cells[2] + row.sum; }"
    )
    code = crosstl.translate(str(path), backend="opencl", format_output=False)
    assert "cells[1]" in code
    if not validators.available("opencl"):
        pytest.skip("needs an OpenCL C compiler")
    result = validators.validate("opencl", code, "compute")
    assert result.accepted, result.log
