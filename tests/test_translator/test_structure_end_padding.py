"""A member behind a structure with 64-bit and 32-bit numbers keeps its byte: Slang starts it in the padding."""

import struct

import pytest

from tests.kernel_value_helpers import kernel_values

METAL = """#include <metal_stdlib>
using namespace metal;
struct Part { long a; float b; };
struct S { packed_float3 v; Part x; float y; Part z[2]; float w; };
kernel void k(constant S* s [[buffer(0)]], device float* o [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    o[0] = s[i + 1].y;
    o[1] = s[1].z[i + 1].b;
    o[2] = s[1].w;
    o[3] = s[0].w + s[1].x.b;
}
"""
HLSL = """struct Part { double a; float b; };
struct S { Part x; float y; float3 v; Part z[2]; float w; };
StructuredBuffer<S> s : register(t0);
RWStructuredBuffer<float> o : register(u1);
[numthreads(1, 1, 1)]
void main(uint3 i : SV_DispatchThreadID) {
    o[0] = s[i.x + 1].y;
    o[1] = s[1].z[i.x + 1].b;
    o[2] = s[1].w;
    o[3] = s[0].v.z + s[1].x.b;
}
"""


def _values(tmp_path, source, target, element, elements, **options):
    data = b"".join(struct.pack(element, *values) for values in elements)
    words = list(struct.unpack(f"<{len(data) // 4}I", data))
    buffers = [("I", words), ("f", [-1.0] * 4)]
    return kernel_values(
        tmp_path, source, target, buffers, 1, dx_layout=True, **options
    )[1]


@pytest.mark.parametrize("target", ["slang", "directx", "opengl", "vulkan", "wgsl"])
def test_members_behind_metal_structures(tmp_path, target):
    elements = [range(1, 12), range(21, 32)]
    values = _values(tmp_path, METAL, target, "<3f4xqf4xf4xqf4xqf4xf4x", elements)
    assert values == [26, 30, 31, 11 + 25]


@pytest.mark.parametrize("target", ["slang", "directx", "vulkan"])
def test_members_behind_hlsl_structures(tmp_path, target):
    elements = [range(1, 12), range(21, 32)]
    values = _values(
        tmp_path, HLSL, target, "<df4x4fdf4xdf4xf4x", elements, suffix=".hlsl"
    )
    assert values == [23, 30, 31, 6 + 22]
