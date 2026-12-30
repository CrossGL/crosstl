"""Constants that are infinite or no number, which a WGSL const-expression cannot be."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
from tools.coverage import validators

SOURCE = """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer B { int o[]; };
const float INF = 1.0 / 0.0;
const float FAR = 3.0e38;
const float LIMITS[3] = float[3](FAR * 10.0, 1.0, -INF);
const float BASE = 2.0;
const vec3 MIXED = vec3(BASE, INF, BASE);
float nearest = INF;
void main() {
    float x = float(o[8]);
    { float BASE = 7.0; o[0] = int(MIXED.x + MIXED.z + BASE); }
    o[1] = int(x < LIMITS[o[8]]) + 10 * int(x > LIMITS[o[8] + 2]);
    o[2] = int(x > -INF);
    const float big = 3.0e38;
    o[3] = int(x < big * 2.0) + 10 * int(x > -big * 2.0);
    o[4] = int(x < MIXED.y);
    o[5] = int(x < nearest);
    nearest = min(nearest, 4.0);
    o[6] = int(nearest);
    { float INF = 3.0; o[7] = int(INF); }
}
"""
VALUES = [11, 11, 1, 11, 1, 1, 4, 3, 0]


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl", "slang"])
def test_infinite_constants_have_their_values(tmp_path, target):
    values = kernel_values(
        tmp_path, SOURCE, target, [("i", [0] * 9)], 1, suffix=".comp"
    )
    assert list(values[0]) == VALUES


METAL = """#include <metal_stdlib>
using namespace metal;
constant float FAR = INFINITY;
constant float2 RANGE = float2(-INFINITY, INFINITY);
kernel void farthest(device float* x [[buffer(0)]], device int* o [[buffer(1)]]) {
    o[0] = x[0] < FAR;
    o[1] = x[0] > RANGE.x && x[0] < RANGE.y;
    o[2] = x[0] < 1.0f / 0.0f;
    o[3] = isnan(NAN);
}
"""


def test_a_metal_constant_can_be_infinite(tmp_path):
    values = kernel_values(
        tmp_path, METAL, "wgsl", [("f", [2.0]), ("i", [0] * 4)], 1, suffix=".metal"
    )
    assert list(values[1]) == [1, 1, 1, 1]


def test_finite_constants_stay_constants(tmp_path):
    path = tmp_path / "k.comp"
    path.write_text(SOURCE)
    code = crosstl.translate(str(path), backend="wgsl")
    assert "const FAR: f32" in code and "const BASE: f32" in code
    assert "const INF" not in code and "const MIXED" not in code
    if validators.missing("wgsl"):
        pytest.skip("no WGSL compiler")
    result = validators.validate("wgsl", code, "compute")
    assert result.accepted, result.log
