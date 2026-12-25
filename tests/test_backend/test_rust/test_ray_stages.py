"""Ray tracing entry points of rust-gpu read as CrossGL's DXR form, and written for each target."""

from __future__ import annotations

import pytest

import crosstl
from tests.test_translator.test_codegen.test_rust_codegen import (
    assert_generated_rust_smoke_compiles,
    generate_code,
    parse_code,
    tokenize_code,
)

PRELUDE = """#![no_std]
use spirv_std::arch::{execute_callable, ignore_intersection, report_intersection, terminate_ray};
use spirv_std::glam::*;
use spirv_std::ray_tracing::{AccelerationStructure, RayFlags};
use spirv_std::spirv;

pub struct Payload { pub color: Vec4 }
pub struct Attributes { pub normal: Vec3 }
pub struct Data { pub value: Vec4 }
"""

GENERATION = """
#[spirv(ray_generation)]
pub fn generate(
    #[spirv(launch_id)] id: UVec3,
    #[spirv(launch_size)] size: UVec3,
    #[spirv(ray_payload)] payload: &mut Payload,
    #[spirv(callable_data)] data: &mut Data,
    #[spirv(descriptor_set = 0, binding = 0)] scene: &AccelerationStructure,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] pixels: &mut [Vec4],
) {
    let flags = RayFlags::OPAQUE | RayFlags::CULL_BACK_FACING_TRIANGLES;
    payload.color = Vec4::ZERO;
    unsafe {
        scene.trace_ray(flags, 0xff, 0, 1, 2, vec3(id.x as f32, 0.0, 0.0), 0.001, Vec3::Z, 100.0, payload);
        data.value = payload.color;
        execute_callable::<_, 3>(data);
    }
    pixels[(id.y * size.x + id.x) as usize] = data.value;
}
"""

INTERSECTION = """
#[spirv(intersection)]
pub fn intersect(
    #[spirv(hit_attribute)] attributes: &mut Attributes,
    #[spirv(object_ray_direction)] direction: Vec3,
    #[spirv(primitive_id)] primitive: u32,
) {
    attributes.normal = -direction;
    unsafe { report_intersection(1.0 + primitive as f32, 7); }
}
"""

ANY_HIT = """
#[spirv(any_hit)]
pub fn filter(
    #[spirv(incoming_ray_payload)] payload: &mut Payload,
    #[spirv(hit_attribute)] corner: &Vec2,
    #[spirv(instance_custom_index)] custom: u32,
) {
    if corner.x > 0.5 { unsafe { ignore_intersection() } }
    if custom == 3 { unsafe { terminate_ray() } }
    payload.color = vec4(corner.x, corner.y, 0.0, 1.0);
}
"""

CLOSEST_HIT = """
#[spirv(closest_hit)]
pub fn shade(
    #[spirv(incoming_ray_payload)] payload: &mut Payload,
    #[spirv(hit_attribute)] attributes: &Attributes,
    #[spirv(descriptor_set = 0, binding = 0)] scene: &AccelerationStructure,
    #[spirv(ray_payload)] shadow: &mut Payload,
    #[spirv(ray_tmax)] distance: f32,
) {
    unsafe { scene.trace_ray(RayFlags::NONE, 0xff, 0, 0, 0, Vec3::ZERO, 0.001, attributes.normal, distance, shadow) }
    payload.color = shadow.color;
}
"""

MISS = """
#[spirv(miss)]
pub fn miss_all(
    #[spirv(incoming_ray_payload)] payload: &mut Payload,
    #[spirv(shader_record_buffer)] record: &Data,
) {
    payload.color = record.value;
}
"""

CALLABLE = """
#[spirv(callable)]
pub fn call(#[spirv(incoming_callable_data)] data: &mut Data) {
    data.value = data.value * 2.0;
}
"""

STAGES = {
    "generation": GENERATION,
    "intersection": INTERSECTION,
    "any_hit": ANY_HIT,
    "closest_hit": CLOSEST_HIT,
    "miss": MISS,
    "callable": CALLABLE,
}


def _translate(tmp_path, source, target):
    path = tmp_path / "probe.rs"
    path.write_text(PRELUDE + source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


def _lines(code):
    return [line.strip() for line in code.splitlines()]


def test_trace_ray_becomes_a_ray_description_and_a_trace_call(tmp_path):
    lines = _lines(_translate(tmp_path, GENERATION, "cgl"))
    start = lines.index("RayDesc _rust_ray_1;")
    assert lines[start + 1 : start + 6] == [
        "_rust_ray_1.Origin = vec3(float(DispatchRaysIndex().x), 0.0, 0.0);",
        "_rust_ray_1.TMin = 0.001;",
        "_rust_ray_1.Direction = vec3(0.0, 0.0, 1.0);",
        "_rust_ray_1.TMax = 100.0;",
        "TraceRay(scene, flags, 255, 0, 1, 2, _rust_ray_1, payload);",
    ]
    assert "uint flags = (1u | 16u);" in lines
    assert "accelerationStructureEXT scene @ set(0) @ binding(0);" in lines
    assert {"Payload payload;", "Data data;", "CallShader(3u, data);"} <= set(lines)


def test_an_intersection_stage_reports_its_hit_attribute(tmp_path):
    lines = _lines(_translate(tmp_path, INTERSECTION, "cgl"))
    assert "Attributes attributes;" in lines
    assert "ReportHit((1.0 + float(PrimitiveIndex())), 7, attributes);" in lines


def test_a_helper_does_not_report_an_intersection_without_its_attribute(tmp_path):
    source = INTERSECTION.replace(
        "unsafe { report_intersection(1.0 + primitive as f32, 7); }", "report(1.0);"
    )
    helper = "pub fn report(t: f32) { unsafe { report_intersection(t, 0); } }"
    with pytest.raises(Exception, match="only the entry point can name"):
        _translate(tmp_path, source + helper, "cgl")
    # A program without a hit attribute reports the distance and the kind alone.
    alone = "#[spirv(intersection)]\npub fn intersect() { report(1.0); }\n"
    assert "ReportHit(t, 0);" in _translate(tmp_path, alone + helper, "cgl")


def test_an_intersection_attribute_that_is_not_a_structure_is_refused(tmp_path):
    source = INTERSECTION.replace("&mut Attributes", "&mut Vec3").replace(
        "attributes.normal", "*attributes"
    )
    with pytest.raises(Exception, match="ReportHit takes a structure"):
        _translate(tmp_path, source, "cgl")


def test_a_vec2_hit_attribute_is_the_pair_of_barycentrics(tmp_path):
    code = _translate(tmp_path, ANY_HIT, "cgl")
    assert "in BuiltInTriangleIntersectionAttributes corner @ hit_attribute" in code
    assert "if ((corner.barycentrics.x > 0.5)) {" in code
    assert "IgnoreHit();" in code and "AcceptHitAndEndSearch();" in code


def test_a_trace_call_that_ends_an_unsafe_block_is_a_statement(tmp_path):
    code = _translate(tmp_path, CLOSEST_HIT, "cgl")
    assert "TraceRay(scene, 0u, 255, 0, 0, 0, _rust_ray_1, shadow);" in code
    assert "trace_ray" not in code


def test_the_shader_record_is_a_program_block(tmp_path):
    code = _translate(tmp_path, MISS, "cgl")
    assert "Data record @ glsl_buffer_block(shaderRecordEXT);" in code
    assert "inout Payload payload @ payload" in code


def test_entry_points_share_the_acceleration_structure_they_declare_alike(tmp_path):
    code = _translate(tmp_path, GENERATION + CLOSEST_HIT, "cgl")
    assert code.count("accelerationStructureEXT scene @") == 1


def test_entry_points_that_bind_another_resource_to_a_name_keep_both(tmp_path):
    other = CLOSEST_HIT.replace("binding = 0", "binding = 5")
    code = _translate(tmp_path, GENERATION + other, "cgl")
    declared = [line for line in _lines(code) if "accelerationStructureEXT" in line]
    assert len(declared) == 2
    second = declared[1].split()[1]
    assert second != "scene"
    assert f"TraceRay({second}, 0u," in code


def test_ray_flags_from_bits_are_the_bits(tmp_path):
    source = GENERATION.replace(
        "RayFlags::OPAQUE | RayFlags::CULL_BACK_FACING_TRIANGLES",
        "RayFlags::from_bits_retain(id.z)",
    )
    code = _translate(tmp_path, source, "cgl")
    assert "uint flags = DispatchRaysIndex().z;" in code


def test_a_type_of_the_crate_named_like_the_flags_keeps_its_constants(tmp_path):
    path = tmp_path / "own.rs"
    path.write_text(
        """
        pub struct RayFlags { pub bits: u32 }
        impl RayFlags { pub const OPAQUE: u32 = 40; }
        pub fn flags() -> u32 { RayFlags::OPAQUE }
        """,
        encoding="utf-8",
    )
    code = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert "return 1u;" not in code


@pytest.mark.parametrize("target", ["opengl", "directx", "vulkan", "slang", "rust"])
@pytest.mark.parametrize("stage", STAGES)
def test_each_ray_stage_reaches_every_target_with_ray_pipelines(
    tmp_path, stage, target
):
    code = _translate(tmp_path, STAGES[stage], target)
    assert "trace_ray(" not in code or target == "rust"
    if target == "rust":
        assert_generated_rust_smoke_compiles(code, tmp_path)


def test_rust_output_reads_the_index_intrinsics_as_built_ins(tmp_path):
    code = _translate(tmp_path, INTERSECTION, "rust")
    assert "#[spirv(primitive_id)]" in code
    code = _translate(tmp_path, ANY_HIT, "rust")
    assert "#[spirv(instance_custom_index)]" in code


def test_rust_output_reads_one_barycentric(tmp_path):
    source = """
    shader main {
        struct Payload { vec4 color; }
        ray_any_hit {
            void main(inout Payload payload @ payload, in BuiltInTriangleIntersectionAttributes hit @ hit_attribute) {
                if (hit.barycentrics.x > 0.5) { IgnoreHit(); }
                payload.color.y = hit.barycentrics.y;
            }
        }
    }
    """
    code = generate_code(parse_code(tokenize_code(source)))
    assert "(*hit).x > 0.5" in code
    assert "(*hit).y" in code
    assert "BVec2" not in code
