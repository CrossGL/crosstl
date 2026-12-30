"""Forms that Khronos' and Sascha Willems' Vulkan shaders use and that Slang or WGSL output got wrong or refused."""

import re

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic
from tools.coverage import validators


def _translate(tmp_path, source, name, target, stage, source_backend=None):
    path = tmp_path / name
    path.write_text(source)
    code = crosstl.translate(
        str(path), backend=target, format_output=False, source_backend=source_backend
    )
    language = {"directx": "hlsl"}.get(target, target)
    if validators.available(language):
        verdict = validators.validate(language, code, stage)
        assert verdict.accepted, verdict.log
    return code


def test_a_matrix_times_the_result_of_a_function_is_a_slang_mul(tmp_path):
    source = """#version 450
layout(location = 0) in vec3 n;
layout(location = 0) out vec3 o;
layout(binding = 0) uniform U { mat3 m; } u;
void main() { o = u.m * normalize(n) + normalize(n * 2.0 - 1.0) * u.m; gl_Position = vec4(0.0); }
"""
    code = _translate(tmp_path, source, "n.vert", "slang", "vertex")
    assert code.count("mul(") == 2


def test_the_size_of_a_write_only_image_in_slang(tmp_path):
    source = """#version 450
layout(local_size_x = 1) in;
layout(binding = 0, rgba8) uniform writeonly image2D image;
void main() { imageStore(image, imageSize(image) - 1, vec4(1.0)); }
"""
    assert "writeonly" not in _translate(tmp_path, source, "s.comp", "slang", "compute")


@pytest.mark.parametrize("scalar", ["float", "float2", "uint"])
def test_a_render_target_with_fewer_components_in_slang(tmp_path, scalar):
    source = (
        f"{scalar} main(float2 uv : TEXCOORD0) : SV_TARGET {{ return ({scalar})uv.x; }}"
    )
    code = _translate(tmp_path, source, "t.hlsl", "slang", "fragment")
    assert re.search(rf"\b{scalar} main\(", code)


def test_the_view_index_of_a_glsl_vertex_stage_in_slang(tmp_path):
    source = """#version 450
#extension GL_EXT_multiview : enable
layout(binding = 0) uniform U { mat4 m[2]; } u;
layout(location = 0) in vec4 p;
void main() { gl_Position = u.m[gl_ViewIndex] * p; }
"""
    code = _translate(tmp_path, source, "v.vert", "slang", "vertex")
    assert "SV_ViewID" in code


def _push_constants(member):
    return f"""#version 450
layout(std140, push_constant) uniform Push {{ mat4 m; {member} }} push;
void main() {{ gl_Position = push.m[0]; }}
"""


def test_std140_push_constants_in_slang(tmp_path):
    code = _translate(
        tmp_path, _push_constants("vec3 color;"), "p.vert", "slang", "vertex"
    )
    assert "[[vk::push_constant]]" in code
    with pytest.raises(TranslationDiagnostic, match="std140"):
        _translate(
            tmp_path, _push_constants("float list[2];"), "q.vert", "slang", "vertex"
        )


TASK = """#version 450
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 1) in;
void main() { EmitMeshTasksEXT(gl_NumWorkGroups.x, 1, 1); }
"""


def test_a_task_stage_without_a_payload(tmp_path):
    code = _translate(tmp_path, TASK, "t.task", "slang", "task")
    assert "groupshared CrossGLMeshPayload" in code and "WorkgroupCount()" in code
    source = TASK.replace("gl_NumWorkGroups.x", "3")
    assert "task_payload" in _translate(tmp_path, source, "t.task", "wgsl", "task")


MESH = """#version 450
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 3) in;
layout(triangles, max_vertices = 3, max_primitives = 1) out;
void main() {
    COUNTS
    uint i = gl_LocalInvocationIndex;
    gl_MeshVerticesEXT[i].gl_Position = vec4(float(i), 0.0, 0.0, 1.0);
    if (i == 0u) gl_PrimitiveTriangleIndicesEXT[0] = uvec3(0, 1, 2);
}
"""


@pytest.mark.parametrize("target", ["directx", "slang", "metal"])
def test_mesh_counts_that_the_first_invocation_sets(tmp_path, target):
    first = "if (gl_LocalInvocationIndex == 0) { SetMeshOutputsEXT(3, 1); }"
    source = MESH.replace("COUNTS", first)
    lines = _translate(tmp_path, source, "m.mesh", target, "mesh").splitlines()
    call = next(
        i for i, line in enumerate(lines) if re.search(r"SetMesh|set_primitive_c", line)
    )
    assert "if" not in lines[call - 1]
    varying = first.replace("(3, 1)", "(3, int(gl_LocalInvocationID.x) + 1)")
    with pytest.raises(Exception, match="SetMeshOutputCounts"):
        _translate(tmp_path, MESH.replace("COUNTS", varying), "n.mesh", target, "mesh")


def test_the_type_of_a_ray_intrinsic_in_slang(tmp_path):
    source = """#version 460
#extension GL_EXT_ray_tracing : enable
layout(location = 0) callableDataInEXT vec3 color;
void main() { vec2 pos = vec2(gl_LaunchIDEXT / 8); color = vec3(pos, 0.0); }
"""
    code = _translate(tmp_path, source, "c.rcall", "slang", "ray_callable")
    assert "(DispatchRaysIndex() / 8).xy" in code


def test_an_unread_primitive_id_of_a_patch_constant_function_in_slang(tmp_path):
    source = """
struct V { float4 p : SV_POSITION; };
struct C { float e[3] : SV_TessFactor; float i : SV_InsideTessFactor; };
C constants(InputPatch<V, 3> patch, uint id : SV_PrimitiveID) {
    C c; c.e[0] = c.e[1] = c.e[2] = 1.0; c.i = 1.0; return c;
}
[domain("tri")] [partitioning("integer")] [outputtopology("triangle_cw")]
[outputcontrolpoints(3)] [patchconstantfunc("constants")]
V main(InputPatch<V, 3> patch, uint i : SV_OutputControlPointID) { return patch[i]; }
"""
    code = _translate(tmp_path, source, "h.hlsl", "slang", "tessellation_control")
    assert "SV_PrimitiveID" not in code


POINTS = """#include <metal_stdlib>
using namespace metal;
struct Point { float4 position [[position]]; float size [[point_size]]; half4 color; };
vertex Point vs(uint v [[vertex_id]], const device float4* p [[buffer(0)]]) {
    Point o;
    o.position = p[v];
    o.size = p[v].w;
    o.color = half4(p[v]);
    return o;
}
fragment half4 fs(Point in [[stage_in]]) { return in.color; }
"""


def test_a_point_size_in_a_structure_that_a_slang_fragment_stage_takes(tmp_path):
    code = _translate(tmp_path, POINTS, "p.metal", "slang", "fragment")
    own = re.search(r"struct PointFragment\s*\{(.*?)\}", code, re.S).group(1)
    assert "SV_PointSize" not in own and code.count("SV_PointSize") == 1
    alone = POINTS[: POINTS.index("vertex Point")] + POINTS[POINTS.index("fragment") :]
    code = _translate(tmp_path, alone, "f.metal", "slang", "fragment")
    assert "SV_PointSize" not in code
    with pytest.raises(TranslationDiagnostic, match="point size"):
        _translate(
            tmp_path,
            POINTS.replace("return in.color", "return in.color * in.size"),
            "r.metal",
            "slang",
            "fragment",
        )


def test_per_vertex_inputs_in_slang(tmp_path):
    source = """#version 450
#extension GL_EXT_fragment_shader_barycentric : require
layout(location = 0) in pervertexEXT vec3 color[];
layout(location = 0) out vec4 o;
void main() { o = vec4(color[0] * gl_BaryCoordEXT.x + color[1] * gl_BaryCoordEXT.y, 1.0); }
"""
    code = _translate(tmp_path, source, "b.frag", "slang", "fragment")
    assert code.count("GetAttributeAtVertex(") == 2


def test_the_corners_of_the_hit_triangle_in_slang(tmp_path):
    source = """#version 460
#extension GL_EXT_ray_tracing : enable
#extension GL_EXT_ray_tracing_position_fetch : enable
layout(location = 0) rayPayloadInEXT vec3 hit;
void main() { hit = gl_HitTriangleVertexPositionsEXT[0] + gl_HitTriangleVertexPositionsEXT[2]; }
"""
    code = _translate(tmp_path, source, "p.rchit", "slang", "ray_closest_hit")
    assert "HitTriangleVertexPosition(2)" in code


def test_a_constant_buffer_selects_a_case_in_slang(tmp_path):
    source = """#include <metal_stdlib>
using namespace metal;
kernel void k(device int* o [[buffer(0)]], constant int& n [[buffer(1)]]) {
    switch (n) { case 1: o[0] = 3; break; default: o[0] = n; }
}
"""
    code = _translate(tmp_path, source, "c.metal", "slang", "compute")
    assert "switch (int(n))" in code


def test_the_arithmetic_on_ballots_in_slang(tmp_path):
    source = """#version 450
#extension GL_KHR_shader_subgroup_ballot : require
layout(local_size_x = 8) in;
layout(std430, binding = 0) buffer O { uint o[]; };
void main() {
    uvec4 b = subgroupBallot((gl_LocalInvocationIndex & 1u) == 0u);
    o[0] = subgroupBallotBitCount(b) + subgroupBallotExclusiveBitCount(b) + subgroupBallotFindMSB(b);
}
"""
    code = _translate(tmp_path, source, "b.comp", "slang", "compute")
    assert "crossgl_WaveBallotBitCount(" in code


def test_an_array_of_textures_before_later_bindings_in_slang(tmp_path):
    source = """#version 450
layout(binding = 7) uniform sampler2D many[26];
layout(binding = 9) uniform sampler2D one;
layout(location = 0) out vec4 o;
void main() { o = texture(many[3], vec2(0.0)) + texture(one, vec2(0.0)); }
"""
    code = _translate(tmp_path, source, "a.frag", "slang", "fragment")
    assert "[[vk::binding(7, 0)]]" in code and "register(t7" not in code


SAMPLED = """#version 450
layout(binding = 0) uniform sampler2D s;
layout(location = 0) in vec3 uv;
layout(location = 0) out vec4 o;
float shade(vec2 at) { return texture(s, at).r; }
void main() {
    o = vec4(shade(uv.xy));
    BRANCH
}
"""


def test_a_sample_under_a_condition_in_wgsl(tmp_path):
    directive = "diagnostic(off, derivative_uniformity);"
    source = SAMPLED.replace("BRANCH", "if (uv.z > 0.5) o += shade(uv.zy);")
    assert directive in _translate(tmp_path, source, "c.frag", "wgsl", "fragment")
    source = SAMPLED.replace("BRANCH", "if (uv.z > 0.5) o += 1.0;")
    assert directive not in _translate(tmp_path, source, "d.frag", "wgsl", "fragment")


def test_a_uint_compared_with_the_size_of_a_texture_in_wgsl(tmp_path):
    source = """#version 450
layout(binding = 0) uniform sampler2D s;
layout(binding = 1, rgba8) uniform writeonly image2DArray image;
layout(location = 0) flat in uvec2 g;
layout(location = 0) out vec4 o;
void main() {
    o = vec4(g.x < textureSize(s, 0).x, any(greaterThan(g, imageSize(image).xy)), g.y < imageSize(image).z, 1);
}
"""
    _translate(tmp_path, source, "s.frag", "wgsl", "fragment")


def test_a_subpass_read_beside_a_position_input_in_wgsl(tmp_path):
    source = """
[[vk::input_attachment_index(0)]] SubpassInput color;
struct Input { float4 pos : SV_POSITION; float2 uv : TEXCOORD0; };
float4 main(Input input) : SV_TARGET { return color.SubpassLoad() * input.uv.x; }
"""
    code = _translate(tmp_path, source, "s.hlsl", "wgsl", "fragment")
    assert code.count("@builtin(position)") == 1


@pytest.mark.parametrize("write", ["", "p[v] = float4(0);", "zero(p + v);"])
def test_unwritten_storage_of_a_vertex_stage_is_read_only_in_wgsl(tmp_path, write):
    source = f"""#include <metal_stdlib>
using namespace metal;
struct Instance {{ float4x4 m; }};
void zero(device float4* p) {{ *p = float4(0); }}
vertex float4 vs(uint v [[vertex_id]], device Instance* i [[buffer(0)]], device float4* p [[buffer(1)]])
    [[position]] {{ {write} return i[v].m * p[v]; }}
"""
    path = tmp_path / "v.metal"
    path.write_text(source.replace("    [[position]] {", "{"))
    code = crosstl.translate(str(path), backend="wgsl", format_output=False)
    assert "var<storage, read> i: " in code
    access = "read_write" if write else "read"
    assert re.search(rf"var<storage, {access}> p: ", code)


def test_a_vertex_stage_without_a_position_is_refused_in_wgsl(tmp_path):
    source = """
struct Output { float3 p : POSITION; };
[shader("vertex")]
Output main(float3 p : POSITION) { Output o; o.p = p; return o; }
"""
    with pytest.raises(TranslationDiagnostic, match="without a position"):
        _translate(tmp_path, source, "v.hlsl", "wgsl", "vertex")


def test_an_early_return_before_a_loop_that_steps_by_a_constant(tmp_path):
    source = """#version 450
layout(constant_id = 0) const int STEP = 4;
layout(local_size_x = 4) in;
layout(binding = 0) uniform U { int count; } u;
layout(std430, binding = 1) buffer O { int o[]; };
shared int data[4];
void main() {
    uint index = gl_GlobalInvocationID.x;
    if (index >= u.count) return;
    for (int i = 0; i < u.count; i += STEP) {
        data[gl_LocalInvocationID.x] = i;
        barrier();
        o[index] += data[0];
        barrier();
    }
}
"""
    code = _translate(tmp_path, source, "l.comp", "wgsl", "compute")
    assert "still_running" in code


def test_members_with_byte_offsets_in_a_slang_constant_buffer(tmp_path):
    source = """#version 450
layout(std140, binding = 0) uniform U {
    layout(offset = 16) vec2 a; layout(offset = 48) mat4 m; layout(offset = 128) float l[2]; vec3 z;
} u;
layout(location = 0) out vec4 o;
void main() { o = u.m[1] + u.l[1] + u.a.y + u.z.z; }
"""
    code = _translate(tmp_path, source, "o.frag", "slang", "fragment")
    placed = dict(re.findall(r"(\w+)(?:\[2\])? : packoffset\((c[\d.xyzw]+)\)", code))
    assert placed == {"a": "c1", "m": "c3", "l": "c8", "z": "c10"}


def test_vk_offsets_of_an_hlsl_constant_buffer(tmp_path):
    source = """
cbuffer U : register(b0) { [[vk::offset(16)]] float2 a; [[vk::offset(48)]] float b; };
struct Tail { [[vk::offset(272)]] float alpha; };
cbuffer T : register(b1) { Tail tail; };
float4 main() : SV_Target { return a.y + b + tail.alpha; }
"""
    code = _translate(tmp_path, source, "o.hlsl", "slang", "fragment")
    assert "a : packoffset(c1);" in code and "b : packoffset(c3);" in code
    assert "tail.alpha = asfloat(__crossgl_T_registers[17].x);" in code
    code = _translate(tmp_path, source, "o.hlsl", "directx", "fragment")
    assert "b : packoffset(c3);" in code


def test_a_constant_of_a_function_labels_a_case_in_slang(tmp_path):
    source = """
float4 main(nointerpolation uint n : A) : SV_Target {
    const uint quarter = 8;
    switch (n) { case quarter: return 1.0; default: return 0.0; }
}
"""
    code = _translate(tmp_path, source, "l.hlsl", "slang", "fragment")
    assert "case 8u:" in code


def test_a_block_array_with_a_specialized_size_is_refused_in_slang(tmp_path):
    source = """#version 450
layout(constant_id = 0) const int SIZE = 64;
layout(binding = 0) uniform U { vec4 samples[SIZE]; } u;
layout(location = 0) out vec4 o;
void main() { o = u.samples[3]; }
"""
    with pytest.raises(TranslationDiagnostic, match="sized by 'SIZE'"):
        _translate(tmp_path, source, "s.frag", "slang", "fragment")


@pytest.mark.parametrize("stage", ["vertex", "fragment"])
def test_the_view_index_in_wgsl(tmp_path, stage):
    output = "gl_Position" if stage == "vertex" else "o"
    declared = "" if stage == "vertex" else "layout(location = 0) out vec4 o;"
    source = f"""#version 450
#extension GL_EXT_multiview : enable
layout(binding = 0) uniform U {{ vec4 v[2]; }} u;
{declared}
void main() {{ {output} = u.v[gl_ViewIndex]; }}
"""
    name = "v.vert" if stage == "vertex" else "v.frag"
    code = _translate(tmp_path, source, name, "wgsl", stage)
    assert "@builtin(view_index)" in code
