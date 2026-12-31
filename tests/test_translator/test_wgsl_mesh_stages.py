"""Mesh and task stages in WGSL, with wgpu's extension ``wgpu_mesh_shader``."""

import re

import pytest

import crosstl
from crosstl.translator.semantics.wgsl_mesh_stages import WgslMeshStageUnsupportedError
from tools.coverage import validators

HLSL = """struct Payload { uint ids[4]; float scale; };
struct V { float4 pos : SV_Position; float3 normal : NORMAL; uint mat : MATERIAL; float2 uv : TEXCOORD0; };
struct P { uint id : SV_PrimitiveID; bool cull : SV_CullPrimitive; uint tag : TAG; float3 c : COLOR1; };
groupshared Payload gp;
StructuredBuffer<float4> verts : register(t0);
[numthreads(4,1,1)] [shader("amplification")]
void as_main(uint gid : SV_GroupThreadID, uint3 dt : SV_DispatchThreadID) {
    gp.ids[gid] = dt.x; gp.scale = 2.0;
    uint n = WaveActiveSum(verts[dt.x].w > 0.0 ? 1u : 0u);
    if (n == 0u) DispatchMesh(0, 0, 0, gp);
    else DispatchMesh(n, 1, 1, gp);
}
[numthreads(32,1,1)] [outputtopology("triangle")] [shader("mesh")]
void ms_main(uint gi : SV_GroupIndex, uint3 g : SV_GroupID, in payload Payload p,
             out vertices V v[32], out indices uint3 t[16], out primitives P pr[16]) {
    SetMeshOutputCounts(30, 10);
    if (gi < 30) { V o; o.pos = verts[p.ids[g.x] * 32 + gi] * p.scale; o.normal = 0; o.mat = gi; o.uv = float2(gi, 1); v[gi] = o; }
    if (gi < 10) { t[gi] = uint3(gi * 3, gi * 3 + 1, gi * 3 + 2); P q; q.id = gi; q.cull = gi == 7; q.tag = gi; q.c = 1; pr[gi] = q; }
}
[shader("pixel")]
float4 ps_main(float3 no : NORMAL, nointerpolation uint m : MATERIAL, uint pid : SV_PrimitiveID, nointerpolation uint tag : TAG0) : SV_Target {
    return float4(no, m + tag + pid);
}"""
GLSL = """#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 8) in;
layout(lines, max_vertices = 16, max_primitives = 8) out;
layout(location = 0) out vec3 col[];
layout(location = 1) flat out int idx[];
layout(location = 2) perprimitiveEXT out vec2 pp[];
struct Payload { uint a[3]; };
taskPayloadSharedEXT Payload payload;
void main() {
    SetMeshOutputsEXT(16u, 8u);
    uint i = gl_LocalInvocationIndex;
    for (int k = 0; k < 2; ++k) {
        gl_MeshVerticesEXT[i * 2 + k].gl_Position = vec4(k, i, 0, 1);
        col[i * 2 + k] = vec3(payload.a[0]);
        idx[i * 2 + k] = k;
    }
    gl_PrimitiveLineIndicesEXT[i] = uvec2(i * 2, i * 2 + 1);
    gl_MeshPrimitivesEXT[i].gl_CullPrimitiveEXT = i > 5u;
    pp[i] = vec2(i);
}"""
METAL = """#include <metal_stdlib>
using namespace metal;
struct Payload { uint value; };
struct Vertex { float4 position [[position]]; };
struct Primitive { float4 color; };
[[object]] void launch(object_data Payload& payload [[payload]], mesh_grid_properties grid) {
    payload.value = 7;
    grid.set_threadgroups_per_grid(uint3(2, 1, 1));
}
[[mesh]] void probe(const object_data Payload& payload [[payload]],
                    mesh<Vertex, Primitive, 3, 1, topology::triangle> output) {
    output.set_primitive_count(1);
    output.set_vertex(0, Vertex{float4(payload.value, 0, 0, 1)});
    output.set_vertex(1, Vertex{float4(1, 0, 0, 1)});
    output.set_vertex(2, Vertex{float4(0, 1, 0, 1)});
    output.set_primitive(0, Primitive{float4(1, 0, 0, 1)});
    output.set_index(0, 0); output.set_index(1, 1); output.set_index(2, 2);
}"""


def _translate(tmp_path, source, suffix, stage="mesh"):
    path = tmp_path / f"probe{suffix}"
    path.write_text(source)
    code = crosstl.translate(str(path), backend="wgsl", format_output=False)
    if validators.available("wgsl"):
        verdict = validators.validate("wgsl", code, stage)
        assert verdict.accepted, verdict.log + code
    return code


def test_mesh_input_index_is_declared_once_when_only_the_thread_id_is_read(tmp_path):
    source = HLSL.replace(
        "uint gi : SV_GroupIndex", "uint3 mesh_index : SV_GroupThreadID"
    ).replace(
        "SetMeshOutputCounts(30, 10);",
        "uint gi = mesh_index.x; SetMeshOutputCounts(30, 10);",
    )
    code = _translate(tmp_path, source, ".hlsl")
    inputs = code.split("@mesh(", 1)[1].split("{", 1)[0]
    assert inputs.count("@builtin(local_invocation_index)") == 1
    assert "@builtin(local_invocation_id) mesh_index: vec3<u32>" in inputs
    assert "@builtin(local_invocation_index) mesh_index:" not in inputs


def test_task_mesh_and_pixel_shader(tmp_path):
    code = _translate(tmp_path, HLSL, ".hlsl")
    assert "enable wgpu_mesh_shader;" in code
    inputs = code.split("@mesh(", 1)[1].split("{", 1)[0]
    assert inputs.count("@builtin(local_invocation_index)") == 1
    assert "@builtin(local_invocation_index) gi: u32" in inputs
    assert "enable subgroups;" not in code
    # The payload the source fills is the one the task stage hands over.
    assert "var<task_payload> gp: Payload;" in code
    assert "@task\n@payload(gp)" in code
    assert "-> @builtin(mesh_task_size) vec3<u32>" in code
    assert "return vec3<u32>(u32(n), u32(1), u32(1));" in code
    assert "@builtin(vertices) vertices: array<V, 32>" in code
    assert "@builtin(triangle_indices) indices: vec3<u32>" in code


def test_pixel_inputs_take_the_locations_of_the_mesh_outputs(tmp_path):
    code = _translate(tmp_path, HLSL, ".hlsl")
    assert "@location(0) @interpolate(flat) mat: u32" in code
    assert "@per_primitive @location(2) @interpolate(flat) tag: u32" in code
    pixel = code[code.index("fn fragment_main") :]
    assert "@location(1) no: vec3<f32>" in pixel
    assert "@location(0) @interpolate(flat) m: u32" in pixel
    assert "@location(2) @per_primitive @interpolate(flat) tag: u32" in pixel


def test_glsl_lines(tmp_path):
    code = _translate(tmp_path, GLSL, ".mesh")
    assert code.count("@builtin(local_invocation_index)") == 1
    assert "@builtin(line_indices)" in code
    assert "@builtin(cull_primitive)" in code
    assert "@per_primitive @location(2) pp: vec2<f32>" in code
    assert "mesh_output.vertex_count = u32(16u);" in code


def test_metal_object_and_mesh_functions(tmp_path):
    code = _translate(tmp_path, METAL, ".metal")
    assert "@mesh(mesh_output)" in code and "@task" in code
    # A primitive's indices share its structure, so the source's value is copied member by member.
    assert "].color = primitive_value.color;" in code


def _with_member(member):
    return HLSL.replace("float3 c : COLOR1", f"float3 c : COLOR1; {member}")


def test_outputs_naga_lacks_are_refused(tmp_path):
    source = _with_member("uint layer : SV_RenderTargetArrayIndex")
    with pytest.raises(WgslMeshStageUnsupportedError, match="no built-in value"):
        _translate(tmp_path, source, ".hlsl")


@pytest.mark.parametrize("member", ["float2x2 m : M", "float2 m[2] : M"])
def test_matrices_and_arrays_are_written_as_vectors(tmp_path, member):
    code = _translate(tmp_path, _with_member(member), ".hlsl")
    written = re.findall(r"@per_primitive @location\((\d+)\) m_[01]: vec2<f32>", code)
    assert written == ["3", "4"]


def test_a_structure_that_both_stages_take_is_marked_once(tmp_path):
    source = """
struct V { float2 uv : UV; float4 pos : SV_Position; };
struct P { float4 c : COLOR0; float2 size : SIZE; };
[outputtopology("triangle")] [numthreads(1, 1, 1)]
void MSMain(out indices uint3 tris[1], out vertices V verts[3], out primitives P prims[1]) {
    SetMeshOutputCounts(3, 1);
    for (uint i = 0; i < 3; i++) { verts[i].pos = float4(i == 2 ? 3 : -1, i == 1 ? 3 : -1, 0, 1); verts[i].uv = i; }
    tris[0] = uint3(0, 1, 2);
    prims[0].c = 3;
    prims[0].size = float2(6, 20);
}
float4 PSMain(V v, P p) : SV_Target { return float4(v.uv, p.size + p.c.xy); }
"""
    code = _translate(tmp_path, source, ".hlsl")
    assert "@per_primitive @location(1) size: vec2<f32>" in code
