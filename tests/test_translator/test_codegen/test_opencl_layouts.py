"""The byte offsets of block and structure members in OpenCL C output are those of the source's layout rules."""

from .opencl_check import offsets, translate


def test_std140_members(tmp_path):
    source = """#version 460
layout(local_size_x = 1) in;
layout(std140, binding = 0) uniform P { float s; vec3 t; mat3 n; vec2 q; float z[2]; bool on; mat2 k; } p;
layout(std430, binding = 1) buffer B { float o[]; };
void main() { o[0] = p.s + p.t.x + p.n[1].y + p.q.y + p.z[1] + (p.on ? p.k[1].x : 0.0); }
"""
    code = translate(
        tmp_path,
        source,
        "probe.comp",
        offsets(
            "P_t",
            {"s": 0, "t": 16, "n": 32, "q": 80, "z": 96, "on": 128, "k": 144},
            176,
        ),
    )
    assert "P_values.z[1].x" in code
    assert "vload2(0, P_values.k + 4 * (1)).x" in code


def test_hlsl_constant_buffer_members(tmp_path):
    source = """cbuffer C : register(b0) { float a[3]; float b; float3 p; float q; bool f; float2 r; };
RWStructuredBuffer<float> o : register(u1);
[numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
  o[id.x] = a[id.x % 3] + b + p.y + q + (f ? r.y : 2.0);
}
"""
    code = translate(
        tmp_path,
        source,
        "probe.hlsl",
        offsets("C_t", {"a": 0, "b": 36, "p": 48, "q": 60, "f": 64, "r": 68}),
    )
    assert "C_values.a + 4 * (" in code
    assert "(C_values.f) != 0" in code


def test_three_lane_vectors_of_hlsl_structured_buffers_are_packed(tmp_path):
    source = """struct S { float3 a; float b; float3 c; };
RWStructuredBuffer<S> o : register(u0);
[numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) { o[id.x].c.xy += o[id.x].a.yz; o[id.x].a = o[id.x].b; }
"""
    code = translate(
        tmp_path, source, "probe.hlsl", offsets("S", {"a": 0, "b": 12, "c": 16}, 28)
    )
    assert "cgl_unpack_float3(o[id.x].a)" in code
    assert "cgl_pack_float3(" in code


def test_metal_vectors_keep_the_offsets_of_metal(tmp_path):
    source = """#include <metal_stdlib>
using namespace metal;
struct S { packed_float3 a; float b; float3 c; float d; };
kernel void probe(device S* s [[buffer(0)]], uint i [[thread_position_in_grid]]) { s[i].c = float3(s[i].a) * s[i].b; }
"""
    code = translate(tmp_path, source, "probe.metal")
    assert "((i * 12u) + 4u)" in code
    assert "as_float(s[((i * 12u) + 3u)])" in code


def test_a_bool_of_c_and_metal_takes_one_byte(tmp_path):
    source = """struct P { bool a; bool b; int f; bool list[3]; };
__constant__ P p;
__constant__ P table[4];
__constant__ bool on;
__global__ void k(int* o, int i) { o[i] = on && p.a ? p.f + table[i].list[2] : table[i].b; }"""
    checks = [
        offsets("P", {"a": 0, "b": 1, "f": 4, "list": 8}, 12),
        offsets("table_block_t", {"table[1].b": 13}, 48),
        offsets("on_block_t", {"on": 0}, 1),
    ]
    translate(tmp_path, source, "k.cu", "\n".join(checks))
    source = """#include <metal_stdlib>
using namespace metal;
struct F { bool on; bool2 pair; short s; float v; };
kernel void k(device float* o [[buffer(0)]], constant F& f [[buffer(1)]]) { o[0] = f.on ? f.v : f.pair.y ? f.s : 3; }"""
    checks = offsets("F", {"on": 0, "pair": 2, "s": 4, "v": 8}, 12)
    translate(tmp_path, source, "k.metal", checks)
