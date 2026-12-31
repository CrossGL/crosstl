"""Mesh shaders whose vertices and primitives hold structures, arrays and matrices.

Each target takes some of them only: DXC's SPIR-V has no nested structures in mesh outputs, slangc writes matrices
wrongly, WGSL has numbers and vectors. The drawn pixels show that every value still arrives in the fragment shader.
"""

import pytest

from tests.stage_link_helpers import (
    LINK_TARGETS,
    _run,
    _spirv,
    mesh_pixels,
    translated,
)

NESTED = {
    ".hlsl": (
        """
struct Attr { float2 uv : TEXCOORD0; float3 n : NORMAL; };
struct V { Attr a; float4 pos : SV_Position; float4 extra[2] : TEXCOORD4; float2x3 m : M; };
struct P { float3 c : C; float2 d[2] : D; };
[outputtopology("triangle")] [numthreads(3, 1, 1)]
void MSMain(uint i : SV_GroupIndex, out indices uint3 tris[1], out vertices V verts[3], out primitives P prims[1]) {
    SetMeshOutputCounts(3, 1);
    V v;
    v.pos = float4(i == 2 ? 3 : -1, i == 1 ? 3 : -1, 0, 1);
    v.a.uv = i; v.a.n = float3(1, 2, i); v.extra[0] = 1; v.extra[1] = float4(i, 2, 3, 4);
    v.m = float2x3(1, 2, 3, i, 5, 6);
    verts[i] = v;
    if (i == 0) {
        tris[0] = uint3(0, 1, 2);
        P p;
        p.c = 3; p.d[0] = 4; p.d[1] = float2(5, 6);
        prims[0] = p;
    }
}
float4 PSMain(V v, P p) : SV_Target {
    return float4(v.a.uv.x + v.a.n.z, v.extra[1].x + p.d[1].y, v.m[1][0] + 10 * v.m[0][1], p.c.x);
}
"""
    ),
    ".slang": (
        """
struct Attr { float2 uv : TEXCOORD0; float3 n : NORMAL; };
struct V { Attr a; float4 pos : SV_Position; float4 extra[2] : TEXCOORD4; float2x3 m : M; };
struct P { float3 c : C; float2 d[2] : D; };
[outputtopology("triangle")] [numthreads(3, 1, 1)] [shader("mesh")]
void MSMain(uint i : SV_GroupIndex, OutputIndices<uint3, 1> tris, OutputVertices<V, 3> verts,
            OutputPrimitives<P, 1> prims) {
    SetMeshOutputCounts(3, 1);
    verts[i].pos = float4(i == 2 ? 3 : -1, i == 1 ? 3 : -1, 0, 1);
    verts[i].a.uv = i;
    verts[i].a.n = float3(1, 2, i);
    verts[i].extra[0] = 1;
    verts[i].extra[1] = float4(i, 2, 3, 4);
    verts[i].m = float2x3(1, 2, 3, i, 5, 6);
    if (i == 0) {
        tris[0] = uint3(0, 1, 2);
        P p;
        p.c = 3; p.d[0] = 4; p.d[1] = float2(5, 6);
        prims[0] = p;
    }
}
[shader("fragment")]
float4 PSMain(V v, P p) : SV_Target {
    return float4(v.a.uv.x + v.a.n.z, v.extra[1].x + p.d[1].y, v.m[1][0] + 10 * v.m[0][1], p.c.x);
}
"""
    ),
    ".cgl": (
        """
shader nested {
    struct Attr { vec2 uv @TEXCOORD0; vec3 n @NORMAL; };
    struct V { Attr a; vec4 pos @gl_Position; vec4 extra[2] @TEXCOORD4; };
    mesh {
        @outputtopology("triangle") @numthreads(3, 1, 1)
        @stage_entry void MSMain(
            uint i @gl_LocalInvocationIndex, @indices out uvec3 tris[1], @vertices out V verts[3]
        ) {
            SetMeshOutputCounts(3, 1);
            verts[i].pos = vec4(i == 2 ? 3.0 : -1.0, i == 1 ? 3.0 : -1.0, 0.0, 1.0);
            verts[i].a.uv = vec2(float(i));
            verts[i].a.n = vec3(1.0, 2.0, float(i));
            for (uint k = 0; k < 2; k++) { verts[i].extra[k] = vec4(float(k * i)); }
            if (i == 0) { tris[0] = uvec3(0, 1, 2); }
        }
    }
    fragment {
        vec4 PSMain(V v) @gl_FragColor @stage_entry {
            return vec4(v.a.uv.x + v.a.n.z, v.extra[1].x + 6.0, v.extra[1].y + 20.0, v.a.n.x + 2.0);
        }
    }
}
"""
    ),
}

BLOCKS = {
    ".mesh": (
        """#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 3) in;
layout(triangles, max_vertices = 3, max_primitives = 1) out;
struct Attr { vec2 uv; vec3 n; };
layout(location = 0) out VertexData { Attr a; vec4 extra[2]; mat2 m; } v_out[];
layout(location = 8) perprimitiveEXT out PrimData { vec3 c; } p_out[];
void main() {
    uint i = gl_LocalInvocationIndex;
    SetMeshOutputsEXT(3, 1);
    v_out[i].a.uv = vec2(i);
    v_out[i].a.n = vec3(1, 2, i);
    v_out[i].extra[0] = vec4(9);
    v_out[i].extra[1] = vec4(i);
    v_out[i].m = mat2(1, 2, i, 4);
    gl_MeshVerticesEXT[i].gl_Position = vec4(i == 2 ? 3 : -1, i == 1 ? 3 : -1, 0, 1);
    if (i == 0) {
        gl_PrimitiveTriangleIndicesEXT[0] = uvec3(0, 1, 2);
        p_out[0].c = vec3(7, 3, 9);
    }
}
"""
    ),
    ".frag": (
        """#version 460
#extension GL_EXT_mesh_shader : require
struct Attr { vec2 uv; vec3 n; };
layout(location = 0) in VertexData { Attr a; vec4 extra[2]; mat2 m; } v_in;
layout(location = 8) perprimitiveEXT in PrimData { vec3 c; } p_in;
layout(location = 0) out vec4 color;
void main() {
    color = vec4(v_in.a.uv.x + v_in.a.n.z, v_in.extra[1].x + 6, v_in.m[1][0] + 10 * v_in.m[0][1], p_in.c.y);
}
"""
    ),
}


def _expected():
    """What all programs draw: ``u`` is the number of the vertex, interpolated."""
    pixels = []
    for y in range(4):
        for x in range(4):
            u = ((y + 0.5) + 2 * (x + 0.5)) / 8
            pixels.append((2 * u, u + 6, u + 20, 3.0))
    return pixels


def _assert_drawn(pixels):
    for drawn, expected in zip(pixels, _expected()):
        assert drawn == pytest.approx(expected, abs=2e-3)


@pytest.mark.parametrize("target", LINK_TARGETS)
@pytest.mark.parametrize("suffix", NESTED)
def test_nested_outputs_reach_the_fragment_shader(tmp_path, suffix, target):
    _assert_drawn(mesh_pixels(tmp_path, {suffix: NESTED[suffix]}, target))


# DXC's SPIR-V numbers the parts of an input in another way than Direct3D, so its modules can't be drawn together.
@pytest.mark.parametrize("target", [t for t in LINK_TARGETS if t != "directx"])
def test_glsl_blocks_with_structures_reach_the_fragment_shader(tmp_path, target):
    _assert_drawn(mesh_pixels(tmp_path, BLOCKS, target))


SEVERAL_STRUCTURES = """
struct V { float2 uv : UV; float4 pos : SV_Position; };
struct P { float4 c : COLOR0; float2 size : SIZE; };
[outputtopology("triangle")] [numthreads(3, 1, 1)]
void MSMain(uint3 t : SV_GroupThreadID, out indices uint3 tris[1], out vertices V verts[3], out primitives P prims[1]) {
    uint i = t.x;
    SetMeshOutputCounts(3, 1);
    verts[i].pos = float4(i == 2 ? 3 : -1, i == 1 ? 3 : -1, 0, 1);
    verts[i].uv = i;
    if (i == 0) {
        tris[0] = uint3(0, 1, 2);
        prims[0].c = 3;
        prims[0].size = float2(6, 20);
    }
}
float4 PSMain(V v, P p) : SV_Target { return float4(2 * v.uv.x, v.uv.y + p.size.x, v.uv.x + p.size.y, p.c.x); }
"""


@pytest.mark.parametrize("target", LINK_TARGETS)
def test_vertex_and_primitive_values_get_locations_of_their_own(tmp_path, target):
    """The fragment shader takes both structures; none of their semantics has a fixed location."""
    _assert_drawn(mesh_pixels(tmp_path, {".hlsl": SEVERAL_STRUCTURES}, target))


STORED_PARTS = """
struct L { float2 uv : UV; nointerpolation uint k : K; };
struct I { L l; float2x3 m : M; };
struct V { I a; float3 e[3] : E; float4 pos : SV_Position; };
struct P { float4 c : COLOR0; float2x2 pm : PM; };
void fill(out L l, uint i) { l.uv = i; l.k = i + 5; }
[outputtopology("triangle")] [numthreads(3, 1, 1)]
void MSMain(uint3 t : SV_GroupThreadID, out indices uint3 tris[1], out vertices V verts[3], out primitives P prims[1]) {
    uint i = t.x;
    SetMeshOutputCounts(3, 1);
    V v;
    fill(v.a.l, i);
    v.a.m = float2x3(1, 2, 3, i, 5, 6);
    for (uint k = 0; k < 3; k++) { v.e[k] = float3(k, i, 1); }
    v.pos = float4(i == 2 ? 3 : -1, i == 1 ? 3 : -1, 0, 1);
    verts[i].pos = v.pos;
    verts[i].a = v.a;
    verts[i].a.m[1][2] = 4;
    for (uint q = 0; q < 3; q++) { verts[i].e[q] = v.e[q] * 2; }
    if (i == 0) {
        tris[0] = uint3(0, 1, 2);
        prims[0].c = 1;
        prims[0].pm[0] = float2(1, 2);
        prims[0].pm[1] = float2(3, 4);
    }
}
float4 PSMain(V v, P p) : SV_Target { return float4(v.a.l.uv, v.a.m[1][2], p.pm[1][0]) + v.a.l.k; }
"""
COMPILERS = {
    "opengl": ("glslangValidator", "-V", "--target-env", "vulkan1.3", "-S", "mesh"),
    "directx": ("dxc", "-T", "ms_6_5", "-E", "MSMain"),
    "slang": ("slangc", "-target", "spirv", "-entry", "MSMain", "-stage", "mesh"),
    "wgsl": ("naga", "--spirv-version", "1.4"),
}
FILES = {"opengl": (".glsl", ["-o"]), "directx": (".hlsl", ["-Fo"])}
FILES.update({"slang": (".slang", ["-o"]), "wgsl": (".wgsl", [])})


@pytest.mark.parametrize("target", [*COMPILERS, "vulkan"])
def test_stores_to_parts_of_matrices_compile(tmp_path, target):
    """DXC's compiler crashes on a store to a row of a mesh shader's output, slangc and WGSL take no matrix there."""
    code = translated(tmp_path, STORED_PARTS, ".hlsl", target)
    if target == "vulkan":
        _spirv(tmp_path, code, target, "mesh", with_mesh=True)
        return
    suffix, output = FILES[target]
    path = tmp_path / f"written{suffix}"
    path.write_text(code)
    _run(*COMPILERS[target], path, *output, tmp_path / "written.spv")


NARROW_POSITIONS = """
#include <metal_stdlib>
using namespace metal;
struct V { float4 pos [[position]]; float2 uv; };
using Mesh = metal::mesh<V, void, 4, 2, topology::triangle>;
[[mesh, max_total_threads_per_threadgroup(4)]]
void corners(Mesh m, ushort2 t [[thread_position_in_threadgroup]], ushort g [[threadgroup_position_in_grid]],
             ushort li [[thread_index_in_threadgroup]]) {
    V v;
    v.pos = float4(t.x, t.y, 0, 1);
    v.uv = float2(g);
    m.set_vertex(li, v);
    if (li == 0) {
        m.set_primitive_count(1);
        m.set_index(0, 0); m.set_index(1, 1); m.set_index(2, 2);
    }
}
"""


def test_mesh_threads_have_narrow_positions(tmp_path):
    """Direct3D gives a mesh shader ``uint`` positions of up to three components, a Metal one may ask for ``ushort2``."""
    path = tmp_path / "corners.hlsl"
    path.write_text(translated(tmp_path, NARROW_POSITIONS, ".metal", "directx"))
    options = ("-T", "ms_6_5", "-E", "MSMain", "-enable-16bit-types")
    _run("dxc", *options, path, "-Fo", tmp_path / "corners.dxil")


def test_a_block_of_primitives_is_an_output_of_primitives(tmp_path):
    """``perprimitiveEXT out Block {...}`` says so before ``out``, not at the members."""
    code = translated(tmp_path, BLOCKS[".mesh"], ".mesh", "directx")
    assert "out primitives" in code
