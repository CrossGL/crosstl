"""Rust output of mesh, task, geometry, tessellation and ray stages in the form each source language gives them."""

import pytest

import crosstl
from tools.coverage.validators import host_sized_rust


def translate(tmp_path, source, suffix):
    path = tmp_path / f"shader{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend="rust", format_output=False)


HLSL_TASK = """
struct Payload { uint value; };
groupshared Payload payload;
[numthreads(4, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { payload.value = id.x; DispatchMesh(1, 1, 1, payload); }
"""
METAL_TASK = """
#include <metal_stdlib>
using namespace metal;
struct Payload { uint value; };
[[object]] void probe(object_data Payload& payload [[payload]], mesh_grid_properties grid) {
    payload.value = 1;
    grid.set_threadgroups_per_grid(uint3(1, 1, 1));
}
"""


@pytest.mark.parametrize(
    "source, suffix", [(HLSL_TASK, ".hlsl"), (METAL_TASK, ".metal")]
)
def test_shared_task_payload_is_the_payload_parameter(tmp_path, source, suffix):
    code = translate(tmp_path, source, suffix)
    assert "#[spirv(task_payload_workgroup_ext)] payload: &mut Payload" in code
    assert "emit_mesh_tasks_ext_payload(" in code
    assert "#[spirv(workgroup)] payload" not in code


METAL_MESH = """
#include <metal_stdlib>
using namespace metal;
struct Vertex { float4 position [[position]]; float2 uv; };
Vertex corner(uint i) { return Vertex{float4(i), float2(i)}; }
[[mesh]] void probe(mesh<Vertex, void, 3, 1, topology::triangle> output%s) {
    output.set_primitive_count(1);
    output.set_vertex(0, Vertex{float4(0.0, 0.0, 0.0, 1.0), float2(0.5)});
    output.set_vertex(1, corner(1));
    output.set_vertex(2, corner(2));
    output.set_index(0, 0);
    output.set_index(1, 1);
    output.set_index(2, 2);
}
"""


def test_whole_mesh_vertex_is_written_member_by_member(tmp_path):
    code = translate(tmp_path, METAL_MESH % "", ".metal")
    assert "output_vertices_position[0] = Vec4::new(0.0, 0.0, 0.0, 1.0);" in code
    assert "output_vertices_uv[0] = Vec2::new(0.5, 0.5);" in code
    # A value that is not a constructor call is evaluated once.
    assert code.count("corner(1)") == 1
    assert "output_vertices[" not in code


def test_mesh_group_size_that_the_host_chooses_is_a_macro(tmp_path):
    source = METAL_MESH % ", uint lid [[thread_index_in_threadgroup]]"
    code = translate(tmp_path, source.replace("corner(2)", "corner(lid)"), ".metal")
    assert "threads($x, $y, $z)" in code
    assert "crossgl_workgroup_size!(probe);" in code


def test_mesh_stage_without_shared_state_has_one_invocation(tmp_path):
    source = """
#include <metal_stdlib>
using namespace metal;
struct Vertex { float4 position [[position]]; };
[[mesh]] void probe(mesh<Vertex, void, 1, 1, topology::point> output) {
    output.set_primitive_count(1);
    output.set_vertex(0, Vertex{float4(0.0, 0.0, 0.0, 1.0)});
    output.set_index(0, 0);
}
"""
    assert "mesh_ext(threads(1, 1, 1)" in translate(tmp_path, source, ".metal")


def test_host_size_macro_follows_the_crate_attributes():
    source = "#![no_std]\n#![feature(asm_experimental_arch)]\nuse a::b;\n\ncrossgl_workgroup_size!(k);\n"
    sized = host_sized_rust(source)
    lines = sized.splitlines()
    assert lines[0] == "#![no_std]"
    assert lines[1].startswith("#![feature(asm_experimental_arch)] macro_rules!")
    assert len(lines) == len(source.splitlines())


HLSL_GEOMETRY = """
struct V { float4 position : SV_Position; float2 uv : TEXCOORD0; };
[maxvertexcount(3)]
void main(triangle V input[3], inout TriangleStream<V> stream) {
    for (uint i = 0; i < 3; i++) { V v = input[i]; v.uv *= 2.0; stream.Append(v); }
    stream.RestartStrip();
}
"""


def test_hlsl_geometry_stream_becomes_vertex_emission(tmp_path):
    code = translate(tmp_path, HLSL_GEOMETRY, ".geom.hlsl")
    assert "triangles" in code and "output_triangle_strip" in code
    assert "output_vertices = 3" in code
    assert "emit_vertex()" in code and "end_primitive()" in code


SPIRV_FORM_GEOMETRY = """
shader main {
    @glsl_interface_block(out)
    @glsl_interface_block_name(gl_PerVertex)
    struct gl_PerVertex { float4 gl_Position; float gl_PointSize; }
    geometry {
        layout(points, invocations = 2) in;
        layout(points, max_vertices = 1) out;
        float4 gl_Position @output @gl_Position;
        float gl_PointSize @output @gl_PointSize;
        int gl_InvocationID @input @gl_InvocationID;
        float4 position[1] @input @location(0);
        void main() {
            gl_Position = position[0] * float(gl_InvocationID);
            EmitVertex();
            EndPrimitive();
        }
    }
}
"""


def test_declared_builtins_of_a_geometry_stage_are_builtins(tmp_path):
    code = translate(tmp_path, SPIRV_FORM_GEOMETRY, ".cgl")
    assert "#[spirv(invocation_id)]" in code
    assert "#[spirv(position)]" in code
    assert "gl_PerVertex" not in code


GLSL_RAY = """#version 460
#extension GL_EXT_ray_tracing : require
struct Payload { vec4 color; };
layout(location = 0) rayPayloadEXT Payload first;
layout(location = 2) rayPayloadEXT Payload second;
layout(location = 0) callableDataEXT Payload data;
layout(binding = 1) uniform accelerationStructureEXT scene;
layout(std430, binding = 0) buffer Output { vec4 outp[]; };
void main() {
    second.color = vec4(0.0);
    traceRayEXT(scene, gl_RayFlagsNoneEXT, 0xFF, 0u, 1u, 0u, vec3(0.0), 0.5, vec3(0.0, 0.0, 1.0), 100.0, %s);
    executeCallableEXT(3u, 0);
    outp[0] = second.color + data.color;
}
"""


def test_glsl_ray_payload_is_named_by_its_location(tmp_path):
    code = translate(tmp_path, GLSL_RAY % 2, ".rgen")
    assert "#[spirv(ray_payload)] second: &mut Payload" in code
    assert "#[spirv(callable_data)] data: &mut Payload" in code
    assert ".trace_ray(" in code
    call = code.split(".trace_ray(")[1].split(") }")[0]
    assert call.endswith("0.5, Vec3::new(0.0, 0.0, 1.0), 100.0, second")
    assert "execute_callable::<_, 3>(data)" in code


def test_glsl_ray_payload_location_without_a_variable_is_refused(tmp_path):
    with pytest.raises(Exception, match="names location 1, which 0 variables"):
        translate(tmp_path, GLSL_RAY % 1, ".rgen")


def test_glsl_hit_values_are_entry_parameters(tmp_path):
    source = """#version 460
#extension GL_EXT_ray_tracing : require
struct Payload { vec4 color; };
layout(location = 0) rayPayloadInEXT Payload payload;
hitAttributeEXT vec2 attributes;
void main() { payload.color = vec4(attributes, 0.0, 1.0); }
"""
    code = translate(tmp_path, source, ".rchit")
    assert "#[spirv(incoming_ray_payload)] payload: &mut Payload" in code
    assert "#[spirv(hit_attribute)] attributes: &mut Vec2" in code


def test_helper_invocation_is_an_input_that_helpers_receive(tmp_path):
    source = """#version 450
layout(location = 0) out vec4 color;
float weight() { return gl_HelperInvocation ? 1.0 : 0.0; }
void main() { color = vec4(weight()); }
"""
    code = translate(tmp_path, source, ".frag")
    assert "#[spirv(helper_invocation)]" in code
    assert "fn weight() " not in code


def test_fine_and_coarse_widths_are_derivatives(tmp_path):
    source = """#version 450
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
void main() { color = vec4(fwidthFine(uv), fwidthCoarse(uv)); }
"""
    code = translate(tmp_path, source, ".frag")
    assert "Derivative::fwidth_fine(" in code and "Derivative::fwidth_coarse(" in code


def test_sixteen_bit_float_numbers(tmp_path):
    source = """#version 460
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Values { float values[]; };
void main() {
    float16_t v = float16_t(values[0]);
    float16_t w = v * v;
    values[1] = float(w);
}
"""
    code = translate(tmp_path, source, ".comp")
    assert "#![feature(f16)]" in code
    assert "let v: f16 =" in code and "float16_t" not in code


def test_geometric_functions_of_numbers(tmp_path):
    source = """
__kernel void probe(__global float* a) {
    a[0] = distance(a[1], a[2]) + length(a[3]) + dot(a[4], a[5]);
}
"""
    code = translate(tmp_path, source, ".cl")
    assert "((a[1]) - (a[2])).abs()" in code
    assert "(a[3]).abs()" in code
    assert "((a[4]) * (a[5]))" in code
