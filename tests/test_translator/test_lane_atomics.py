"""Atomic operations on one component of an integer vector in a buffer or in group memory."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values, run_code

BLOCK = """#version 460
layout(local_size_x = 1) in;
struct S { uint a; uvec4 v; int w[3]; };
layout(std430, binding = 0) buffer B { uvec3 v; uint n; ivec2 t[2]; S s[]; } b;
layout(std430, binding = 1) buffer O { float o[]; };
void main() {
    uint k = uint(o[3]);
    atomicAdd(b.v.x, 3u);
    atomicMax(b.v[1], 2000000000u);
    atomicAdd(b.v[k + 2], 1u);
    o[0] = float(atomicExchange(b.t[1].y, 5));
    atomicOr(b.s[1].v.z, 64u);
    atomicAdd(b.s[0].w[2], -4);
    o[1] = float(atomicCompSwap(b.n, b.n, 9u));
}
"""

BUFFERS = """struct S { uint3 v; uint n; };
RWStructuredBuffer<S> b : register(u1);
RWStructuredBuffer<uint4> w : register(u2);
RWStructuredBuffer<float> o : register(u3);
[numthreads(1, 1, 1)] void main() {
    uint k = uint(o[3]), old;
    InterlockedAdd(b[0].v.x, 3u, old);
    InterlockedMax(b[1].v[1], 2000000000u);
    InterlockedAdd(b[1].v[k + 2], 2u);
    InterlockedAdd(w[1][k + 2], 2u);
    InterlockedAdd(w[1].w, 5u);
    o[0] = float(old * 100 + b[0].v.x);
}
"""

GROUP_MEMORY = """struct P { float w; uint4 v; int2 t[2]; };
RWStructuredBuffer<float> o : register(u1);
groupshared int2 g[3];
groupshared uint3 h;
groupshared P p[2];
[numthreads(4, 1, 1)] void main(uint i : SV_GroupIndex) {
    if (i == 0) {
        g[1] = int2(3, 4); h = uint3(1, 2, 3);
        p[1].w = 0.5; p[1].v = uint4(1, 2, 3, 4); p[1].t[1] = int2(5, 6);
    }
    GroupMemoryBarrierWithGroupSync();
    InterlockedAdd(g[1].x, 2);
    InterlockedAdd(g[1][i & 1], 5);
    InterlockedAdd(h.z, i * 3);
    InterlockedAdd(h[i % 3], 1u);
    InterlockedAdd(p[1].v[i], 1u);
    InterlockedAdd(p[1].t[1].y, 2);
    GroupMemoryBarrierWithGroupSync();
    if (i == 0) {
        o[0] = g[1].x * 100 + g[1].y;
        o[1] = h.x * 10000 + h.y * 100 + h.z;
        P q = p[1];
        o[2] = q.v.x * 1000 + q.v.y * 100 + q.v.z * 10 + q.v.w;
        o[3] = q.t[1].y + q.w;
    }
}
"""


def _values(tmp_path, source, target, buffers, suffix):
    dx_layout = target == "directx"
    return kernel_values(
        tmp_path, source, target, buffers, 1, suffix=suffix, dx_layout=dx_layout
    )


@pytest.mark.parametrize("target", sorted(set(VALUE_TARGETS) - {"rust"}))
def test_a_storage_block_counts_in_vector_components(tmp_path, target):
    buffers = [("I", list(range(1, 33))), ("f", [0.0] * 4)]
    expected = run_code(tmp_path, "glsl", BLOCK, buffers, 1)
    assert expected[0][:4] == [4, 2000000000, 4, 9] and expected[1][:2] == [8.0, 4.0]
    assert _values(tmp_path, BLOCK, target, buffers, ".comp") == expected


@pytest.mark.parametrize("target", sorted(set(VALUE_TARGETS) - {"rust"}))
def test_a_structured_buffer_counts_in_vector_components(tmp_path, target):
    buffers = [
        ("I", [5, 6, 7, 8, 9, 10, 11, 12]),
        ("I", list(range(8))),
        ("f", [0.0] * 4),
    ]
    assert _values(tmp_path, BUFFERS, target, buffers, ".hlsl") == [
        [8, 6, 7, 8, 9, 2000000000, 13, 12],
        [0, 1, 2, 3, 4, 5, 8, 12],
        [508.0, 0.0, 0.0, 0.0],
    ]


@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl", "slang"])
def test_group_memory_counts_in_vector_components(tmp_path, target):
    values = _values(tmp_path, GROUP_MEMORY, target, [("f", [0.0] * 4)], ".hlsl")
    assert values == [[2114.0, 30322.0, 2345.0, 14.5]]


def test_metal_addresses_a_component_through_its_vector(tmp_path):
    path = tmp_path / "atomics.hlsl"
    path.write_text(BUFFERS)
    code = re.sub(
        r"\s+", "", crosstl.translate(str(path), backend="metal", format_output=False)
    )
    # Metal has no address of a vector's component, and none of a converted copy.
    assert "(reinterpret_cast<deviceuint*>(&b[1].v)+1)" in code
    assert "(reinterpret_cast<deviceuint*>(&b[1].v)+(k+2))" in code
    assert "(reinterpret_cast<deviceuint*>(&w[1])+(k+2))" in code
    assert "(reinterpret_cast<deviceuint*>(&w[1])+3)" in code
