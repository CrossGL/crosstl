"""Geometry, tessellation, mesh and task entry points of rust-gpu read as CrossGL, and written for each target."""

from __future__ import annotations

import pytest

import crosstl
from crosstl.backend.import_refusals import RustImportRefused
from crosstl.translator.codegen.rust_refusals import RustLoweringRefused
from tests.test_translator.test_codegen.test_rust_codegen import (
    assert_generated_rust_smoke_compiles,
    generate_code,
    parse_code,
    tokenize_code,
)

PRELUDE = "#![no_std]\nuse spirv_std::glam::*;\nuse spirv_std::spirv;\n"

GEOMETRY = """
#[spirv(geometry(input_lines = 2, output_triangle_strip = 3, output_vertices = 4, invocations = 2))]
pub fn main(
    #[spirv(invocation_id)] id: u32,
    #[spirv(position)] corner: [Vec4; 2],
    color: [Vec4; 2],
    #[spirv(position)] out_position: &mut Vec4,
    #[spirv(flat)] out_index: &mut u32,
    out_color: &mut Vec4,
) {
    for i in 0..2usize {
        *out_position = corner[i] * (id + 1) as f32;
        *out_color = color[i];
        *out_index = id;
        unsafe { spirv_std::arch::emit_vertex() };
    }
    unsafe { spirv_std::arch::end_primitive() };
}
"""

CONTROL = """
#[spirv(tessellation_control(output_vertices = 3, triangles, spacing_fraction_odd, vertex_order_cw))]
pub fn main(
    #[spirv(invocation_id)] id: u32,
    #[spirv(patch_vertices)] count: u32,
    value: [Vec4; 3],
    out_value: &mut [Vec4; 3],
    #[spirv(tess_level_outer)] outer: &mut [f32; 4],
    #[spirv(tess_level_inner)] inner: &mut [f32; 2],
) {
    out_value[id as usize] = value[id as usize] * count as f32;
    outer[0] = 1.0;
    outer[1] = 2.0;
    outer[2] = 3.0;
    inner[0] = 4.0;
}
"""

EVALUATION = """
#[spirv(tessellation_evaluation(triangles, spacing_equal, vertex_order_ccw))]
pub fn main(
    #[spirv(tess_coord)] mut coord: Vec3,
    #[spirv(tess_level_outer)] outer: [f32; 4],
    #[spirv(position)] corner: [Vec4; 3],
    value: [Vec4; 3],
    #[spirv(position)] out_position: &mut Vec4,
    out_value: &mut Vec4,
) {
    coord.x *= outer[1];
    *out_position = corner[0] * coord.x + corner[1] * coord.y + corner[2] * coord.z;
    *out_value = value[0];
}
"""


MESH = """#[derive(Clone, Copy)]
#[repr(C)]
pub struct Payload { pub scale: f32, pub count: u32 }
#[spirv(mesh_ext(threads(8, 2, 1), output_vertices = 6, output_primitives_ext = 2, output_triangles_ext))]
pub fn mesh_main(
    #[spirv(local_invocation_index)] index: u32,
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(task_payload_workgroup_ext)] payload: &Payload,
    #[spirv(position)] positions: &mut [Vec4; 6],
    color: &mut [Vec3; 6],
    #[spirv(per_primitive_ext)] tint: &mut [Vec4; 2],
    #[spirv(primitive_id, per_primitive_ext)] ids: &mut [i32; 2],
    #[spirv(primitive_triangle_indices_ext)] indices: &mut [UVec3; 2],
) {
    unsafe { spirv_std::arch::set_mesh_outputs_ext(6, 2) };
    for i in 0..6usize {
        positions[i] = Vec4::splat(payload.scale) * i as f32;
        positions[i].w = 1.0;
        color[i] = Vec3::new(group.x as f32, 0.0, 1.0);
    }
    if index < 2 {
        tint[index as usize] = Vec4::ONE;
        ids[index as usize] = index as i32;
        indices[index as usize] = UVec3::new(0, 1, 2) + UVec3::splat(index * 3);
    }
}
"""

TASK = """
#[spirv(task_ext(threads(1)))]
pub fn task_main(#[spirv(task_payload_workgroup_ext)] payload: &mut Payload) {
    payload.scale = 0.5;
    payload.count = 2;
    unsafe { spirv_std::arch::emit_mesh_tasks_ext_payload(payload.count, 1, 1, payload) };
}
"""


def _translate(tmp_path, source, target):
    path = tmp_path / "probe.rs"
    path.write_text(PRELUDE + source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


def _flat(text):
    return " ".join(text.split())


def test_geometry_interface_is_glsls(tmp_path):
    imported = _flat(_translate(tmp_path, GEOMETRY, "cgl"))
    for expected in (
        "layout(lines, invocations = 2) in;",
        "layout(triangle_strip, max_vertices = 4) out;",
        # rust-gpu gives an array one location per element, and a separate count to each direction.
        "in vec4 color[2] @ location(0);",
        "out uint out_index @ flat @ location(0);",
        "out vec4 out_color @ location(1);",
        "void main()",
        "uint id = uint(gl_InvocationID);",
        "gl_Position = (gl_in[i].gl_Position *",
        "EmitVertex();",
    ):
        assert expected in imported, imported


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("opengl", "gl_in[i].gl_Position"),
        ("directx", "inout TriangleStream<GeometryOutput>"),
        ("slang", "[instance(2)]"),
        ("vulkan", " InputLines"),
    ],
)
def test_geometry_reaches_the_targets_with_the_stage(tmp_path, target, expected):
    assert expected in _translate(tmp_path, GEOMETRY, target)


@pytest.mark.parametrize(
    "call, emitted",
    [
        ("emit_vertex()", "EmitVertex()"),
        ("end_primitive()", "EndPrimitive()"),
        ("emit_stream_vertex::<0>()", "EmitStreamVertex(0)"),
        ("end_stream_primitive::<0>()", "EndStreamPrimitive(0)"),
    ],
)
def test_geometry_storage_buffers_are_not_stream_parameters(tmp_path, call, emitted):
    source = """
#[spirv(geometry(input_points = 1, output_points = 1, output_vertices = 1))]
pub fn emit(
    #[spirv(storage_buffer, descriptor_set = 2, binding = 3)] inputs: &[u32],
    #[spirv(storage_buffer, descriptor_set = 2, binding = 7)] output: &mut [u32],
) {
    unsafe { spirv_std::arch::CALL };
    output[0] = inputs[0];
}
""".replace("CALL", call)
    imported = _flat(_translate(tmp_path, source, "cgl"))
    assert "StructuredBuffer<uint> inputs @ set(2) @ binding(3);" in imported
    assert "RWStructuredBuffer<uint> output @ set(2) @ binding(7);" in imported
    assert "void main()" in imported
    assert emitted in imported

    code = _translate(tmp_path, source, "rust")
    assert "descriptor_set = 2, binding = 3" in code
    assert "descriptor_set = 2, binding = 7" in code
    assert f"spirv_std::arch::{call}" in code
    assert_generated_rust_smoke_compiles(code, tmp_path)


@pytest.mark.parametrize("source", [GEOMETRY, CONTROL, EVALUATION])
def test_primitive_stages_round_trip(tmp_path, source):
    assert_generated_rust_smoke_compiles(_translate(tmp_path, source, "rust"), tmp_path)


def test_tessellation_interface_is_glsls(tmp_path):
    control = _flat(_translate(tmp_path, CONTROL, "cgl"))
    assert "layout(vertices = 3) out;" in control
    assert (
        '@domain("tri") @partitioning("fractional_odd") @outputtopology("triangle_cw") void main()'
        in control
    )
    assert "out vec4 out_value[3] @ location(0);" in control
    assert "gl_TessLevelOuter[2] = 3.0;" in control
    evaluation = _flat(_translate(tmp_path, EVALUATION, "cgl"))
    assert "layout(triangles, equal_spacing, ccw) in;" in evaluation
    assert "vec3 coord = gl_TessCoord;" in evaluation
    assert "gl_TessLevelOuter[1]" in evaluation
    assert " SpacingFractionalOdd" in _translate(tmp_path, CONTROL, "vulkan")
    assert "layout(triangles, equal_spacing, ccw) in;" in _translate(
        tmp_path, EVALUATION, "opengl"
    )


@pytest.mark.parametrize(
    ("source", "reason"),
    [
        (GEOMETRY.replace("input_lines = 2, ", ""), "an input primitive"),
        (GEOMETRY.replace("output_vertices = 4, ", ""), "output_vertices"),
        (GEOMETRY.replace("invocations = 2", "quads"), r"geometry\(quads\)"),
        (GEOMETRY.replace("spirv(flat)", "spirv(view_index)"), "out_index"),
        (EVALUATION.replace("triangles, ", "triangles, quads, "), "a domain"),
        (
            GEOMETRY.replace(
                "*out_color = color[i];", "*out_color = helper(out_color);"
            ).replace(
                "out_color: &mut Vec4", "#[spirv(point_size)] out_color: &mut Vec4"
            ),
            "'out_color' is gl_PointSize",
        ),
        (
            MESH.replace("Vec4::ONE;", "helper(positions);"),
            "'positions' is used as a whole array",
        ),
        (MESH.replace("output_primitives_ext = 2, ", ""), "output_primitives_ext"),
    ],
)
def test_what_has_no_form_is_refused(tmp_path, source, reason):
    with pytest.raises(Exception, match=reason) as raised:
        _translate(tmp_path, source, "cgl")
    assert getattr(raised.value, "project_diagnostic_code", None), raised.value


def test_a_block_statement_ends_at_its_brace(tmp_path):
    source = """
#[spirv(geometry(input_points, output_points, output_vertices = 1))]
pub fn main(value: [Vec4; 1], #[spirv(position)] out_position: &mut Vec4) {
    unsafe { spirv_std::arch::emit_vertex(); }
    *out_position = value[0];
    let k = unsafe { 2.0 } * value[0].x;
    { k }.max(1.0);
}
"""
    imported = _flat(_translate(tmp_path, source, "cgl"))
    assert "EmitVertex(); gl_Position = value[0];" in imported
    assert "* value[0].x" in imported


def test_a_whole_input_array_is_copied(tmp_path):
    source = """
fn middle(corners: [Vec4; 2]) -> Vec4 {
    (corners[0] + corners[1]) * 0.5
}

#[spirv(geometry(input_lines, output_points, output_vertices = 1))]
pub fn main(#[spirv(position)] corner: [Vec4; 2], #[spirv(position)] out_position: &mut Vec4) {
    *out_position = middle(corner) + corner[0];
    unsafe { spirv_std::arch::emit_vertex() };
}
"""
    imported = _flat(_translate(tmp_path, source, "cgl"))
    assert "corner[1] = gl_in[1].gl_Position;" in imported
    assert "gl_Position = (middle(corner) + gl_in[0].gl_Position);" in imported


def test_a_control_stage_writes_its_vertex_position(tmp_path):
    source = CONTROL.replace("    out_value: &", "    #[spirv(position)] out_value: &")
    imported = _flat(_translate(tmp_path, source, "cgl"))
    assert "gl_out[uint(id)].gl_Position = (value[uint(id)]" in imported


def test_mesh_interface_is_glsls(tmp_path):
    imported = _flat(_translate(tmp_path, MESH, "cgl"))
    for expected in (
        "Payload payload_ @ taskPayloadSharedEXT;",
        "max_vertices = 6",
        "max_primitives = 2",
        "triangles",
        "out vec3 color[6] @ location(0);",
        "perprimitive out vec4 tint[2] @ location(6);",
        "void main() @numthreads(8, 2, 1)",
        "SetMeshOutputCounts(6, 2);",
        "gl_MeshVerticesEXT[i].gl_Position.w = 1.0;",
        "gl_MeshPrimitivesEXT[uint(gl_LocalInvocationIndex)].gl_PrimitiveID = int(",
        "gl_PrimitiveTriangleIndicesEXT[uint(gl_LocalInvocationIndex)] =",
    ):
        assert expected in imported, imported


@pytest.mark.parametrize("target", ["opengl", "directx", "slang", "vulkan"])
def test_a_mesh_and_its_task_stage_reach_the_targets(tmp_path, target):
    translated = _translate(tmp_path, MESH + TASK, target)
    if target == "directx":
        assert "[numthreads(8, 2, 1)]" in translated
        assert "in payload Payload payload_" in translated
        # Each stage has the payload variable it uses.
        assert "groupshared Payload payload_1;" in translated
        assert "DispatchMesh(payload_1.count, 1, 1, payload_1);" in translated
    if target == "slang":
        assert translated.count("numthreads(8, 2, 1)") == 1


@pytest.mark.parametrize(
    "source", [MESH, MESH[: MESH.index("#[spirv(mesh_ext")] + TASK]
)
def test_mesh_and_task_stages_round_trip(tmp_path, source):
    assert_generated_rust_smoke_compiles(_translate(tmp_path, source, "rust"), tmp_path)


def _rust(source):
    return generate_code(parse_code(tokenize_code(source)))


def test_rust_output_reads_and_writes_the_per_vertex_blocks(tmp_path):
    code = _rust("""
        shader Probe {
            tessellation_control {
                layout(vertices = 3) out;
                void main() {
                    gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;
                    gl_out[gl_InvocationID].gl_PointSize = 2.0;
                    gl_TessLevelOuter[0] = 1.0;
                }
            }
        }
        """)
    flat = _flat(code)
    assert "#[spirv(position)] gl_in_position: [Vec4; 32]" in flat, code
    assert "#[spirv(position)] gl_out_position: &mut [Vec4; 3]" in flat, code
    assert "#[spirv(point_size)] gl_out_point_size: &mut [f32; 3]" in flat, code
    assert_generated_rust_smoke_compiles(code, tmp_path)


def test_other_per_vertex_members_are_refused():
    with pytest.raises(RustLoweringRefused, match="gl_in"):
        _rust("""
            shader Probe {
                geometry {
                    layout(points) in;
                    layout(points, max_vertices = 1) out;
                    void main() {
                        gl_Position = vec4(gl_in[0].gl_ClipDistance[0]);
                        EmitVertex();
                    }
                }
            }
            """)


@pytest.mark.parametrize(
    "source,expected",
    [
        (CONTROL, "gl_TessLevelOuter[2] = 3.0;"),
        (EVALUATION, "coord.x *= gl_TessLevelOuter[1];"),
    ],
)
def test_rust_patch_level_declarations_round_trip(tmp_path, source, expected):
    emitted = _translate(tmp_path, source, "rust")
    assert "OpDecorate" in emitted
    reimported = _flat(_translate(tmp_path, emitted, "cgl"))
    assert expected in reimported
    assert "asm!" not in reimported


@pytest.mark.parametrize(
    "source,before,after",
    [
        (CONTROL, "level = in(reg) gl_TessLevelInner", "level = in(reg) out_value"),
        (CONTROL, "OpDecorate {level} Patch", "OpDecorate {level} Flat"),
        (CONTROL, "OpDecorate {level} Patch", 'OpDecorate {level} Patch", "OpKill'),
        (EVALUATION, "0.0f32; 4", "0.0f32; 2"),
        (EVALUATION, "typeof{ptr} Input", "typeof{ptr} Output"),
        (EVALUATION, "BuiltIn TessLevelOuter", "BuiltIn TessLevelInner"),
        (EVALUATION, "OpDecorate %var Patch", "OpDecorate %value Patch"),
        (EVALUATION, "OpLoad _ %var", "OpLoad _ {ptr}"),
        (EVALUATION, "OpStore {ptr} %value", "OpStore {ptr} %var"),
        (EVALUATION, "in(reg) &mut levels", "in(reg) &mut value"),
        (EVALUATION, "levels };", "levels[0] = 1.0; levels };"),
        (EVALUATION, "use core::arch::asm;", "use other::asm;"),
    ],
)
def test_patch_levels_require_the_complete_interface_declaration(
    tmp_path, source, before, after
):
    emitted = _translate(tmp_path, source, "rust")
    assert before in emitted
    with pytest.raises(RustImportRefused, match="inline assembly"):
        _translate(tmp_path, emitted.replace(before, after), "cgl")


def test_level_input_precedes_uniform_locals_and_reaches_helpers(tmp_path):
    code = _rust("""
        shader Probe {
            uniform float scale;
            tessellation_evaluation {
                layout(triangles, equal_spacing, ccw) in;
                float get_level() {
                    return gl_TessLevelInner[0] * scale;
                }
                void main() {
                    gl_Position = vec4(get_level());
                }
            }
        }
        """)
    assert code.index("let gl_TessLevelInner = unsafe") < code.index("let scale:")
    imported = _translate(tmp_path, code, "cgl")
    assert "get_level(scale, gl_TessLevelInner)" in imported
    assert "gl_TessLevelInner[0] * scale" in imported
    assert_generated_rust_smoke_compiles(code, tmp_path)
