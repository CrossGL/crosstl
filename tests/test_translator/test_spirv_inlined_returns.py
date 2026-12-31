"""A function that SPIR-V output writes in place of its call gives its result the type that it returns."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

# A function that gets a buffer has no counterpart in SPIR-V with logical addressing, so its body replaces the call.
METAL = """#include <metal_stdlib>
using namespace metal;
uint scaled(device const float* p, uint i) { return p[i] * 2.5f; }
int lowered(device const float* p, uint i) { return short(p[i]) - 2.6f; }
float halved(device const uint* n, uint i) { return n[i] / 2; }
bool second_bit(device const uint* n, uint i) { return n[i] & 2; }
uint2 pair(device const float* p, uint i) { return uint2(float2(p[i], -p[i]) * -3.0f + 40.0f); }
kernel void run(device const float* p [[buffer(0)]], device const uint* n [[buffer(1)]],
                device float* o [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  o[6 * i] = scaled(p, i) * 2;
  o[6 * i + 1] = float(lowered(p, i)) / 4;
  o[6 * i + 2] = halved(n, i) / 4;
  o[6 * i + 3] = second_bit(n, i) + second_bit(n, i);
  o[6 * i + 4] = scaled(p, i) / 2;
  o[6 * i + 5] = (pair(p, i) / 2).x;
}
"""

HLSL = """
StructuredBuffer<float> p : register(t0);
StructuredBuffer<uint> n : register(t1);
RWStructuredBuffer<float> o : register(u2);
uint scaled(StructuredBuffer<float> values, uint i) { return values[i] * 2.5f; }
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    o[2 * i] = scaled(p, i) * 2;
    o[2 * i + 1] = scaled(p, i) / 2;
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_results_of_metal_functions(tmp_path, target):
    buffers = [("f", [1.5, 7.7]), ("I", [6, 9]), ("f", [0.0] * 12)]
    written = kernel_values(tmp_path, METAL, target, buffers, 2)[2]

    assert written == [6, -0.25, 0.75, 2, 1, 17, 38, 1, 1, 0, 9, 8]


@pytest.mark.parametrize("target", ["vulkan", "opengl", "wgsl"])
def test_results_of_hlsl_functions(tmp_path, target):
    buffers = [("f", [1.5, 7.7]), ("I", [0]), ("f", [0.0] * 4)]
    written = kernel_values(tmp_path, HLSL, target, buffers, 2, suffix=".hlsl")[2]

    assert written == [6, 1, 38, 9]
