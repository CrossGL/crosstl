"""Structures that HLSL's and GLSL's rules place, in Metal output: the values that a kernel reads and writes.

A Metal structure has one declaration, with explicit padding and arrays of registers where a constant buffer holds it
(``codegen/metal_hlsl_buffer_layout.py``). The programs below use such structures in every other place too: in a
structured buffer, as a local, as a constant, built from a list of values, and as elements of an array whose last
register another member shares. Clang runs the Metal output; lavapipe runs the output for another target, which reads the
same bytes.
"""

from __future__ import annotations

import re

import pytest

import crosstl
from crosstl.translator.codegen.hlsl_buffer_layout import (
    HLSL_CBUFFER_LAYOUT,
    HlslLayoutError,
    array_type,
    scalar_type,
    struct_placements,
    struct_type,
)
from crosstl.translator.codegen.metal_hlsl_buffer_layout import MetalHlslBufferLayouts
from tests.kernel_value_helpers import kernel_values
from tests.metal_kernel_on_cpu import run_metal_kernel

HEADER = """
RWStructuredBuffer<float> o : register(u2);
"""
ENTRY = (
    "[numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) { uint i = id.x;"
)

# One structure in a constant buffer and in a structured buffer, whose rules place its members differently.
SHARED = (
    HEADER
    + """
struct Inner { float2 uv; float w[2]; };
struct Light { float3 pos; float w[3]; float2x3 m; Inner inner[2]; bool on; };
cbuffer U : register(b0) { Light light; Light more[2]; };
RWStructuredBuffer<Light> lights : register(u1);
float total(Light l) { return l.pos.y + l.w[2] * 2 + l.m[1][2] * 4 + l.inner[1].uv.x * 8 + l.inner[0].w[1] * 16; }
"""
    + ENTRY
    + """
  o[0] = total(light); o[1] = total(more[i + 1]); o[2] = total(lights[i + 1]);
  lights[0] = more[1]; lights[1].w[i + 1] = 5; lights[1].inner[1].uv += 1;
  Light copied = lights[i]; o[3] = total(copied) + (copied.on ? 0.5 : 0);
}
"""
)

# Values that give a structure's members in order, not its padding or the registers of its arrays.
LISTS = (
    HEADER
    + """
struct Point { float3 p; float2 q; };
struct Light { float3 pos; float range; float2 uv; float w[3]; Point points[2]; bool3 on[2]; };
cbuffer U : register(b0) { Light light; };
static const Light RED = { float3(1, 2, 3), 4, float2(5, 6), { 7, 8, 9 }, { { 10, 11, 12, 13, 14 }, { 15, 16, 17, 18, 19 } },
                           { bool3(true, false, true), bool3(false, true, false) } };
static const Light BOTH[2] = { RED, { 1, 1, 2, 3, 4, 5, 6, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 1, 2, true, true, true, false, false, true } };
float total(Light l) {
  float sum = l.pos.z + l.range * 2 + l.uv.y * 4 + l.w[1] * 8 + l.w[2] * 16 + l.points[1].p.y * 32 + l.points[1].q.x * 64;
  return sum + (l.on[1].z ? 128 : 0) + (l.on[0].x ? 256 : 0) + (l.on[1].x ? 512 : 0);
}
Light make(float x) {
  Point point = { float3(x, x + 1, x + 2), float2(3, 4) };
  Light made = { float3(x, 1, 2), 3, float2(4, 5), { 6, x, 8 }, { point, { float3(9, 8, x), float2(7, 6) } },
                 { bool3(false, true, true), bool3(true, x > 1, true) } };
  return made;
}
"""
    + ENTRY
    + """
  o[0] = total(RED); o[1] = total(BOTH[i + 1]); o[2] = total(make(i + 7)); o[3] = total(light);
  Light l = RED; float w[3] = { 1, 2, 3 }; l.w = w; l.on[i + 1] = bool3(true, true, true); l.points[i + 1].p[1] = 30; o[4] = total(l);
  float back[3] = l.w; o[5] = back[1] + BOTH[0].points[0].q.y;
}
"""
)

BLOCKS = """#version 450
layout(local_size_x = 1) in;
struct Light { vec3 pos; float range; vec2 uv; float w[3]; mat3 m; };
layout(std140, binding = 0) uniform U { Light light; Light more[2]; };
layout(std430, binding = 1) buffer L { Light lights[]; };
layout(std430, binding = 2) buffer O { float o[]; };
const Light RED = Light(vec3(1, 2, 3), 4.0, vec2(5, 6), float[3](7.0, 8.0, 9.0), mat3(1, 2, 3, 4, 5, 6, 7, 8, 9));
float total(Light l) { return l.pos.x + l.range * 2.0 + l.w[1] * 4.0 + l.w[2] * 8.0 + l.m[2].y * 16.0; }
Light make(float x) { return Light(vec3(x, 1, 2), 3.0, vec2(4, 5), float[3](6.0, x, 8.0), mat3(x)); }
void main() {
  uint i = gl_GlobalInvocationID.x;
  Light local = light;
  o[0] = total(local) + total(make(3.0)); o[1] = total(lights[i + 1]); o[2] = total(RED) + total(more[i + 1]);
  lights[i] = make(7.0); lights[1].w[i + 1] = 6.0; o[3] = total(lights[1]); lights[2] = RED;
}
"""

# HLSL doesn't pad the last element of an array: the member after it starts in the element's register.
ARRAYS = (
    HEADER
    + """
struct Light { float3 pos; float3 color; };
struct Item { float2 uv; };
struct All { float w[3]; float after; float3 v[2]; float z; Light l[2]; float k; bool2 on[2]; float q; };
cbuffer U : register(b0) { Light lights[3]; float count; Item items[2]; float4 last; float w[3]; float after; bool2 on[2]; };
cbuffer V : register(b1) { All all; };
float total(All a) {
  return a.w[2] + a.after * 2 + a.v[1].y * 4 + a.z * 8 + a.l[1].color.z * 16 + a.k * 32 + (a.on[1].y ? 64 : 0) + a.q * 128;
}
"""
    + ENTRY
    + """
  o[0] = lights[i].color.z + lights[2].color.y * 2 + count * 4 + items[i + 1].uv.y * 8 + last.x * 16;
  o[1] = w[i + 1] + after * 2 + (on[1].x ? 4 : 0);
  All a = all; o[2] = total(a);
  a.w[i + 1] = 5; a.v[i + 1] = float3(1, 2, 3); a.v[i].y = 9; a.v[1][2] = 4; a.v[1].x += 1;
  a.l[1].color = float3(7, 8, 9); a.l[i].pos.x = 3; a.on[1] = bool2(false, true); a.on[0].x = true;
  o[3] = total(a); o[4] = a.v[0].y + a.v[1].z * 16 + a.l[0].pos.x * 256 + a.w[1] * 4096 + a.v[1].x * 65536;
  All b = { { 1, 2, 3 }, 4, { float3(1, 2, 3), float3(4, 5, 6) }, 7, { { float3(1, 1, 1), float3(2, 2, 2) }, { float3(3, 3, 3), float3(4, 4, 4) } },
            8, { bool2(true, false), bool2(false, true) }, 9 };
  o[5] = total(b); o[6] = b.w[1] + b.v[1].z * 16 + (b.on[0].x ? 256 : 0);
}
"""
)

MATRICES = (
    HEADER
    + """
struct M { float2x2 a[2]; float b; row_major float3x2 r[2][2]; float c; float3x3 n[1]; };
cbuffer U : register(b0) { float2x2 a[2]; float b; M m; float3x2 t[3]; float2 u; };
"""
    + ENTRY
    + """
  o[0] = a[i][1][0] + a[i + 1][0][1] * 2 + b * 4;
  o[1] = m.a[1][1][1] + m.b * 2 + m.r[i + 1][1][2][1] * 4 + m.c * 8 + m.n[0][2][1] * 16;
  o[2] = t[i + 2][2][1] + u.y * 2;
  M l = m;
  l.a[i + 1] = float2x2(1, 2, 3, 4); l.a[i][1][0] = 7; l.a[1][0][i + 1] += 8;
  l.r[1][i] = float3x2(1, 2, 3, 4, 5, 6); l.r[1][1][2][0] = 11;
  o[3] = l.a[1][0][1] + l.a[1][1][0] * 16 + l.a[0][1][0] * 256 + l.r[1][0][2][1] * 4096 + l.r[1][1][2][0] * 65536;
  o[4] = l.b + l.c * 2;
  float2x2 copied[2] = l.a; float2 v = mul(l.a[1], float2(1, 2)); l.a[0][1] = v;
  o[5] = copied[1][0][1] + v.x * 16 + v.y * 256 + l.a[0][1][1] * 4096;
}
"""
)

# ``tail`` and ``last`` start in the last register of the structure above them, which Metal's matrices and vectors of
# four components would fill.
TAILS = (
    HEADER
    + """
struct Bone { row_major float4x4 m; float4 q[2]; float2 k; };
struct Skin { float4x4 bind; Bone bones[2]; };
cbuffer U : register(b0) { Bone one; float2 tail; Skin skin; float last; Skin skins[2]; float end; };
float total(Bone b) { return b.m[1][2] + b.m[2][1] * 2 + b.q[1].z * 4 + b.k.y * 8; }
"""
    + ENTRY
    + """
  o[0] = total(one) + tail.x * 16 + tail.y * 32; o[1] = total(skin.bones[i + 1]) + skin.bind[3][1] * 16 + last * 32;
  o[2] = total(skins[i + 1].bones[i]) + end * 16;
  Skin s = skin; s.bones[1] = one; s.bones[1].m[i + 1][2] = 5; s.bones[1].q[1] = float4(1, 2, 3, 4); s.bones[1].q[i + 1].z += 2;
  s.bind[3] = float4(9, 8, 7, 6);
  o[3] = total(s.bones[i + 1]) + s.bind[3][1] * 16;
  Bone made = { one.m, { float4(1, 2, 3, 4), float4(5, 6, 7, 8) }, float2(9, 10) }; o[4] = total(made);
}
"""
)

WIDE = (
    HEADER
    + """
struct W { int64_t a[2]; uint64_t b; uint64_t3 v[2]; int64_t c; uint64_t2 p[2]; };
cbuffer U : register(b0) { int64_t a[2]; float x; W w; float y; uint64_t4 q[2]; float z; };
float low(uint64_t v) { return float(uint(v >> 32) >> 20) + float(uint(v & 0xffffffff) >> 20); }
"""
    + ENTRY
    + """
  o[0] = low(a[i + 1]) + x; o[2] = low(q[1].w) + z + low(q[i].x);
  o[1] = low(w.a[1]) + low(w.b) * 2 + low(w.v[i + 1].z) * 4 + low(w.c) * 8 + low(w.p[1].y) * 16 + y;
  W l = w; l.a[i + 1] = 5; l.v[1] = uint64_t3(1, 2, 3); l.v[0].y = 9; l.p[1].x = 4;
  o[3] = float(uint(l.a[1])) + float(uint(l.v[1].z)) * 16 + float(uint(l.v[0].y)) * 256 + float(uint(l.p[1].x)) * 4096;
}
"""
)

# Each program, a target that places its buffers too, and the numbers that it writes to ``o``.
PROGRAMS = {
    "a structure of two kinds of buffers": (SHARED, "vulkan", (234, 513, 605, 513.5)),
    "values in a list": (LISTS, "vulkan", (2163, 708, 1556, 2567, 3107, 16)),
    "GLSL blocks": (BLOCKS, "vulkan", (670, 589, 330, 557)),
    "arrays": (ARRAYS, "vulkan", (360, 18, 4450, 4502, 152393, 1623, 354)),
    # SPIR-V counts the padding after the last column of a matrix as its own.
    "arrays of matrices": (MATRICES, "opengl", (78, 504, 52, 747322, 65, 48218)),
    "shared last registers": (TAILS, "vulkan", (884, 928, 482, 325, 124)),
    "64-bit integers": (WIDE, "vulkan", (2100, 64814, 4184, 18741)),
}
BUFFERS = [
    ("f", tuple(float((7 * n + 13 * b) % 31 + 1) for n in range(256))) for b in range(3)
]


def metal_text(tmp_path, source):
    path = tmp_path / ("program.comp" if "#version" in source else "program.hlsl")
    path.write_text(source)
    return crosstl.translate(str(path), "metal", format_output=False)


def values_in_metal(tmp_path, source):
    return run_metal_kernel(tmp_path, metal_text(tmp_path, source), BUFFERS)


@pytest.mark.parametrize("name", PROGRAMS)
def test_metal_output_reads_and_writes_the_members_where_the_source_places_them(
    tmp_path, name
):
    source, target, numbers = PROGRAMS[name]
    written = values_in_metal(tmp_path, source)

    assert written[2][: len(numbers)] == list(numbers)
    suffix = ".comp" if "#version" in source else ".hlsl"
    assert written == kernel_values(tmp_path, source, target, BUFFERS, 1, suffix)


def test_a_structure_keeps_metals_matrices_where_no_member_shares_its_last_register(
    tmp_path,
):
    source = re.sub(r"float2? (tail|last|end);", r"float4 \1;", TAILS)
    metal = metal_text(tmp_path, source)

    assert re.search(r"struct Bone \{\n    float4x4 m;\n    float4 q\[2\];", metal)
    assert "_at(" not in metal
    # The structure ends with its last member, where Metal takes a multiple of 16 bytes.
    assert "crosstl_hlsl_cbuffer_float4x4" in metal_text(tmp_path, TAILS)


def test_constant_buffers_refuse_unlowered_double_arrays():
    array = array_type(scalar_type("double"), 2)
    record = struct_type("U", [("d", array)])
    (placement,), _ = struct_placements(record, HLSL_CBUFFER_LAYOUT)
    layouts = MetalHlslBufferLayouts(str)
    with pytest.raises(HlslLayoutError, match="arrays of doubles"):
        layouts.array_member_storage(placement, HLSL_CBUFFER_LAYOUT)


def test_lowered_doubles_in_a_constant_buffer_keep_the_register_stride(tmp_path):
    source = """
        cbuffer U : register(b0) { double d[2]; };
        RWStructuredBuffer<uint> o : register(u0);
        [numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) { o[id.x] = uint(d[id.x]); }
        """
    metal = metal_text(tmp_path, source)
    assert not re.search(r"\bdouble[234]?\b", metal)
    assert "ulong2 d[2];" in metal
    # The second double occupies a new register. Reading the padding would
    # give 101 and rounding through a float would give 16777218.
    registers = [7.875, 101.75, 16777217.75, 2500.5]
    buffers = [("d", registers), ("I", [13, 400, 800, 314159])]
    written = run_metal_kernel(tmp_path, metal, buffers, threads=2)
    assert written == [registers, [7, 16777217, 800, 314159]]
    assert written == kernel_values(tmp_path, source, "vulkan", buffers, 2, ".hlsl")
