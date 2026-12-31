"""Overloads that take a structure by reference beside the number that tells them apart."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

SOURCE = """
#include <metal_stdlib>
using namespace metal;
struct Frame { uint count; float gain; };
struct Camera { float4 tint; float near; };

half4 scatter(half4 color, half4 s, constant Frame& frame, constant Camera& camera) {
  return half4(color.rgb * s.a + s.rgb * color.a * half(camera.near), color.a);
}

half3 scatter(half3 color, half4 s, constant Frame& frame, constant Camera& camera) {
  return scatter(half4(color, 1.0h), s, frame, camera).rgb * half(frame.gain);
}

kernel void shade(
    device float4* result [[buffer(0)]],
    device const float4* from [[buffer(1)]],
    constant Frame& frame [[buffer(2)]],
    constant Camera& camera [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
  half3 color = half3(from[i].xyz) * 2.0h;
  color = scatter(color, half4(from[i]), frame, camera);
  result[i] = float4(half4(color, 1.0h));
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_constant_references_leave_the_choice_to_the_other_arguments(tmp_path, target):
    source = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    camera = [0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0]
    buffers = [("f", [0.0] * 8), ("f", source), ("f", [0.0, 0.5]), ("f", camera)]
    values = kernel_values(tmp_path, SOURCE, target, buffers, 2)
    expected = []
    for x, y, z, w in (source[:4], source[4:]):
        expected += [(2 * c * w + c * 3.0) * 0.5 for c in (x, y, z)] + [1.0]
    assert list(values[0]) == expected
