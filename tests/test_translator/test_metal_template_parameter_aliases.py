"""The value of a Metal function template whose parameters are written with type aliases, in an imported header."""

import pytest

from tests.kernel_value_helpers import kernel_values

HEADER = """#pragma once
#include <metal_stdlib>
using namespace metal;
typedef half xhalf;
typedef half3 xhalf3;
typedef uint index_t;

template <typename Lights>
static xhalf3 shade(xhalf occlusion, xhalf3 albedo, Lights lights, index_t count) {
    half3 sum = half3(0.0h);
    for (index_t i = 0; i < count; ++i) sum += half3(lights[i].xyz);
    return albedo * sum * occlusion;
}
"""

KERNEL = """#import "lights.h"

kernel void light(device float4* out [[buffer(0)]], constant float4* lights [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
    float occlusion = 0.5;
    out[i] = float4(float3(shade(occlusion, xhalf3(1.0h, 2.0h, 3.0h), lights + i, 2)), 1.0);
}
"""


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "slang", "wgsl"])
def test_a_float_argument_converts_to_an_aliased_parameter_type(tmp_path, target):
    (tmp_path / "lights.h").write_text(HEADER)
    lights = [1.0, 2.0, 3.0, 0.0, 4.0, 5.0, 6.0, 0.0, 7.0, 8.0, 9.0, 0.0]
    buffers = [("f", [0.0] * 8), ("f", lights)]
    values = kernel_values(tmp_path, KERNEL, target, buffers, 2)
    assert list(values[0]) == [2.5, 7.0, 13.5, 1.0, 5.5, 13.0, 22.5, 1.0]
