"""Function templates of Metal files whose parameters are written with type aliases, in headers that ``#import`` reads."""

import pytest

import crosstl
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

template <typename T>
static T first_texel(texture2d<T, access::sample> image, xhalf scale) {
    constexpr sampler s(coord::pixel);
    return image.sample(s, float2(0.5)).x * T(scale);
}
"""

KERNEL = """#import "lights.h"

kernel void light(device float4* out [[buffer(0)]], constant float4* lights [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
    float occlusion = 0.5;
    out[i] = float4(float3(shade(occlusion, xhalf3(1.0h, 2.0h, 3.0h), lights + i, 2)), 1.0);
}
"""

TEXTURE = """#import "lights.h"

kernel void texel(texture2d<xhalf> image [[texture(0)]], device half* out [[buffer(0)]],
                  uint i [[thread_position_in_grid]]) {
    float scale = 2.0;
    out[i] = first_texel(image, scale);
}
"""


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "slang", "wgsl"])
def test_a_float_argument_converts_to_an_aliased_parameter_type(tmp_path, target):
    (tmp_path / "lights.h").write_text(HEADER)
    lights = [1.0, 2.0, 3.0, 0.0, 4.0, 5.0, 6.0, 0.0, 7.0, 8.0, 9.0, 0.0]
    buffers = [("f", [0.0] * 8), ("f", lights)]
    values = kernel_values(tmp_path, KERNEL, target, buffers, 2)
    assert list(values[0]) == [2.5, 7.0, 13.5, 1.0, 5.5, 13.0, 22.5, 1.0]


@pytest.mark.parametrize("target", ["directx", "opengl", "slang"])
def test_a_texture_type_matches_with_and_without_its_default_access(tmp_path, target):
    (tmp_path / "lights.h").write_text(HEADER)
    path = tmp_path / "texel.metal"
    path.write_text(TEXTURE)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "first_texel" in code
