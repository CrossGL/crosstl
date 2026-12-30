"""Calls that convert an argument to find their overload, and literals of 64 bits, compared by value."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

HEAD = """#version 450
#extension GL_ARB_gpu_shader_int64 : require
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer A { int a[]; };
layout(std430, binding = 1) buffer O { float o[]; };
"""

OVERLOADS = HEAD + """
float over(vec2 x) { return 1 + x.y; }
float over(float x) { return 2; }
float over(float x, float y) { return 3; }
float over(uint x, uint y) { return 4; }
float list(float x[2]) { return 5 + x[1]; }
float list(float x) { return 6; }
float kind(uint x) { return 9; }
float kind(vec3 x) { return 10 + x.z; }
void put(out float x) { x = 1; }
void put(out int x) { x = 2; }
void main() {
    int i = a[0];
    uint u = 3u;
    float t[2] = float[2](1, 2);
    int k;
    put(k);
    o[0] = over(i) * 10 + over(ivec2(1, 2));
    o[1] = over(i, 1.5) * 10 + over(u, u);
    o[2] = list(t) * 10 + list(i);
    o[3] = kind(i) * 100 + kind(uvec3(1)) * 10 + k;
    o[4] = over(i + 1) + over(uvec2(3u) + 1u) * 10;
}
"""

LITERALS = HEAD + """
void main() {
    uint64_t all = ~0ul - uint64_t(a[0] - 5);
    int64_t low = -1l;
    o[0] = float(uint(all >> 60));
    o[1] = float(uint((0xFul << 36) >> 34));
    o[2] = low == -1L ? float(int(low)) : 5;
    o[3] = float(uint((010ul << 40) >> 38));
    o[4] = all == 0xFFFFFFFFFFFFFFFFul ? 1 : 2;
}
"""

# The same choice in a CrossGL program, whose readers have converted nothing.
CROSSGL = """shader Overloads {
float over(vec2 x) { return 1 + x.y; }
float over(float x) { return 2; }
float over(float x, float y) { return 3; }
float over(uint x, uint y) { return 4; }
float kind(uint x) { return 9; }
float kind(vec3 x) { return 10 + x.z; }
compute {
    buffer int* a;
    buffer float* o;
    layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
    float lane(vec2 x) { return x.x; }
    float lane(float x) { return x * 2; }
    void main() {
        int i = a[0];
        uint u = 3u;
        o[0] = over(i) * 10 + over(ivec2(1, 2));
        o[1] = over(i, 1.5) * 10 + over(u, u);
        o[2] = kind(i) * 100 + kind(uvec3(1)) * 10;
        o[3] = over(i + 1) + over(uvec2(3u) + 1u) * 10;
        o[4] = lane(i) + lane(ivec2(i, 1)) * 100;
    }
}
}
"""

# HLSL: a function of an array, or of an output, beside one of a value.
MEMORY = """
StructuredBuffer<int> a : register(t0);
RWStructuredBuffer<float> o : register(u1);
void step_(inout float x) { x += 1; }
void step_(float2 x) { o[3] = x.y; }
float sum(float v[3]) { return v[0] + v[1] + v[2]; }
float sum(float3 v) { return v.x + v.y + v.z; }
float sum(float v[2]) { return 100 * (v[0] + v[1]); }
[numthreads(1, 1, 1)]
void main() {
    float x = a[0];
    step_(x);
    step_(float2(1, 2));
    float t[3] = { 1, 2, 3 };
    float u[2] = { 1, 2 };
    o[0] = x;
    o[1] = sum(t) + sum(float3(1, 2, 3)) * 10;
    o[2] = sum(u);
    o[4] = 0xFFFFFFFFFFFFFFFFull >> 62;
}
"""


@pytest.mark.parametrize("target", sorted(set(VALUE_TARGETS) - {"rust"}))
@pytest.mark.parametrize(
    "source, suffix, expected",
    [
        (OVERLOADS, ".comp", [23, 34, 76, 1012, 52]),
        (CROSSGL, ".cgl", [23, 34, 1010, 52, 510]),
        (LITERALS, ".comp", [15, 60, -1, 32, 1]),
        (MEMORY, ".hlsl", [6, 66, 300, 2, 3]),
    ],
    ids=["overloads", "crossgl", "literals", "arrays-and-outputs"],
)
def test_values(tmp_path, target, source, suffix, expected):
    if not validators.available(VALUE_TARGETS[target] or "spirv"):
        pytest.skip(f"no validator for {target}")
    buffers = [("i", [5]), ("f", [0.0] * 5)]
    options = {"dx_layout": True} if target == "directx" else {}
    found = kernel_values(
        tmp_path, source, target, buffers, 1, suffix=suffix, **options
    )
    assert found[1] == pytest.approx(expected)
