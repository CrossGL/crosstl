"""Geometry and tessellation entry points of rust-gpu read as CrossGL, and written for each target."""

from __future__ import annotations

import pytest

import crosstl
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
        "corner[1] = gl_in[1].gl_Position;",
        "gl_Position = (corner[i] *",
        "EmitVertex();",
    ):
        assert expected in imported, imported


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("opengl", "gl_in[0].gl_Position"),
        ("directx", "inout TriangleStream<GeometryOutput>"),
        ("slang", "[instance(2)]"),
        ("vulkan", " InputLines"),
    ],
)
def test_geometry_reaches_the_targets_with_the_stage(tmp_path, target, expected):
    assert expected in _translate(tmp_path, GEOMETRY, target)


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
            CONTROL.replace("    out_value: &", "    #[spirv(position)] out_value: &"),
            "'out_value' is gl_Position",
        ),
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
