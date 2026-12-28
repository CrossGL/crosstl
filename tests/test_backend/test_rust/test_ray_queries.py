"""spirv-std's ray queries read as CrossGL's DXR form, and written for each target."""

from __future__ import annotations

import pytest

import crosstl
from crosstl.backend.import_refusals import RustImportRefused
from crosstl.translator.codegen.rust_refusals import RustLoweringRefused
from tests.test_backend.test_rust.test_codegen import parse_and_generate
from tests.test_translator.test_codegen.test_rust_codegen import (
    assert_generated_rust_smoke_compiles,
)

PRELUDE = """#![no_std]
#![feature(asm_experimental_arch)]
use spirv_std::glam::*;
use spirv_std::spirv;
use spirv_std::{ray_query, ray_tracing::*};
"""
QUERY = """
%(helper)s
#[spirv(compute(threads(1)))]
pub fn main(
    #[spirv(descriptor_set = 0, binding = 0)] scene: &AccelerationStructure,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] out: &mut [Vec4],
) {
    ray_query!(let mut query);
    let flags = RayFlags::OPAQUE | RayFlags::CULL_NO_OPAQUE;
    unsafe {
        query.initialize(scene, flags, 0xff, Vec3::ZERO, 0.1, Vec3::Z, 100.0);
        %(body)s
    }
}
"""
TRAVERSAL = """
        while query.proceed() {
            match query.get_candidate_intersection_type() {
                CandidateIntersection::Triangle => query.confirm_intersection(),
                CandidateIntersection::AABB => query.terminate(),
            }
        }
        let t = query.get_committed_intersection_t();
        let corner = query.get_committed_intersection_barycentrics();
        if query.get_committed_intersection_type() == CommittedIntersection::None {
            out[0] = Vec4::ZERO;
        } else {
            out[0] = vec4(t, corner.x, corner.y, query.get_ray_flags().bits() as f32);
        }
"""


def _translate(tmp_path, body, target, helper=""):
    path = tmp_path / "probe.rs"
    source = PRELUDE + QUERY % {"body": body, "helper": helper}
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


def _lines(code):
    return [line.strip() for line in code.splitlines()]


def test_a_query_is_a_local_that_traces_a_ray_description(tmp_path):
    lines = _lines(_translate(tmp_path, TRAVERSAL, "cgl"))
    assert "RayQuery<0> query;" in lines
    start = lines.index("RayDesc _rust_ray_1;")
    assert lines[start + 1 : start + 6] == [
        "_rust_ray_1.Origin = vec3(0.0, 0.0, 0.0);",
        "_rust_ray_1.TMin = 0.1;",
        "_rust_ray_1.Direction = vec3(0.0, 0.0, 1.0);",
        "_rust_ray_1.TMax = 100.0;",
        "query.TraceRayInline(scene, flags, 255, _rust_ray_1);",
    ]


def test_results_have_their_types_and_kinds_their_values(tmp_path):
    lines = _lines(_translate(tmp_path, TRAVERSAL, "cgl"))
    assert "float t = query.CommittedRayT();" in lines
    assert "vec2 corner = query.CommittedTriangleBarycentrics();" in lines
    assert "uint _rust_match_subject_0 = query.CandidateType();" in lines
    assert {"case 0u:", "case 1u:"} <= set(lines)
    assert "if ((query.CommittedStatus() == 0u)) {" in lines


@pytest.mark.parametrize("target", ["opengl", "directx", "vulkan", "slang", "rust"])
def test_a_traversal_reaches_every_target_with_ray_queries(tmp_path, target):
    code = _translate(tmp_path, TRAVERSAL, target)
    assert "get_candidate_intersection_type" not in code or target == "rust"
    if target == "rust":
        assert_generated_rust_smoke_compiles(code, tmp_path)


def test_an_opaque_candidate_box_negates_dxrs_non_opaque_one(tmp_path):
    body = "if query.get_intersection_candidate_aabb_opaque() { out[0] = Vec4::ONE; }"
    code = _translate(tmp_path, body, "cgl")
    assert "(!query.CandidateProceduralPrimitiveNonOpaque())" in code


def test_the_object_matrix_is_read_by_column(tmp_path):
    body = "out[0] = query.get_committed_intersection_object_to_world().w_axis.extend(1.0);"
    code = _translate(tmp_path, body, "cgl")
    assert "query.CommittedObjectToWorld()[3]" in code


def test_the_triangle_corners_are_written_to_a_local(tmp_path):
    body = "out[0] = query.get_intersection_triangle_vertex_positions()[1].extend(1.0);"
    lines = _lines(_translate(tmp_path, body, "cgl"))
    call = next(i for i, line in enumerate(lines) if "VertexPositions(" in line)
    declaration = lines[call - 1]
    name = declaration.split()[1].split("[")[0]
    assert declaration == f"vec3 {name}[3];"
    assert lines[call] == f"query.CandidateTriangleVertexPositions({name});"
    assert f"{name}[1]" in lines[call + 1]


@pytest.mark.parametrize("reference", ["&RayQuery", "&mut RayQuery"])
def test_a_function_receives_the_callers_query(tmp_path, reference):
    helper = f"fn step(query: {reference}) -> bool {{ unsafe {{ query.proceed() }} }}"
    body = "while step(query) { query.confirm_intersection(); }"
    code = _translate(tmp_path, body, "cgl", helper)
    assert "bool step(RayQuery<0> query)" in code
    rust = _translate(tmp_path, body, "rust", helper)
    assert "pub fn step(query: &mut RayQuery) -> bool" in rust
    assert "while step(query)" in rust
    assert_generated_rust_smoke_compiles(rust, tmp_path)


@pytest.mark.parametrize(
    "expression, expected",
    [
        ("flags.contains(RayFlags::OPAQUE)", "((flags & 1u) == 1u)"),
        ("flags.intersects(RayFlags::SKIP_AABBS)", "((flags & 512u) != 0u)"),
        ("flags.is_empty()", "(flags == 0u)"),
        ("flags == RayFlags::empty()", "(flags == 0u)"),
    ],
)
def test_ray_flags_are_tested_on_their_bits(tmp_path, expression, expected):
    code = _translate(tmp_path, f"if {expression} {{ out[0] = Vec4::ONE; }}", "cgl")
    assert expected in code


def test_rust_output_keeps_the_template_flags_of_a_query_parameter(tmp_path):
    source = """
    shader main {
        accelerationStructureEXT scene @ set(0) @ binding(0);
        void start(inout RayQuery<RAY_FLAG_FORCE_OPAQUE> query, RayDesc ray) {
            query.TraceRayInline(scene, 0u, 255u, ray);
        }
        compute {
            void main() {
                RayQuery<RAY_FLAG_FORCE_OPAQUE> query;
                RayDesc ray;
                start(query, ray);
                query.Proceed();
            }
        }
    }
    """
    path = tmp_path / "query.cgl"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend="rust", format_output=False)
    assert "query: &mut RayQuery" in code
    assert "| 0x1u32" in code
    assert_generated_rust_smoke_compiles(code, tmp_path)


@pytest.mark.parametrize(
    "address, method", [("u64", "from_u64"), ("UVec2", "from_vec")]
)
@pytest.mark.parametrize("local", ["inline", "local", "block"])
def test_query_from_device_address(tmp_path, address, method, local):
    # A real consumer ensures the optimizer cannot simply drop the conversion.
    source = PRELUDE + QUERY % {"body": TRAVERSAL, "helper": ""}
    source = source.replace(
        "#[spirv(descriptor_set = 0, binding = 0)] scene: &AccelerationStructure,",
        f"#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] ids: &[{address}],",
    )
    handle = f"AccelerationStructure::{method}(ids[0])"
    if local == "block":
        init = f"let scene = unsafe {{ {handle} }}; query.initialize(&scene,"
    elif local == "local":
        init = f"let scene = {handle}; query.initialize(&scene,"
    else:
        init = f"query.initialize(&spirv_std::ray_tracing::{handle},"
    source = source.replace("query.initialize(scene,", init)
    path = tmp_path / "address.rs"
    path.write_text(source)
    crossgl = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert crossgl.count("accelerationStructureEXT(ids[0])") == 1
    code = crosstl.translate(str(path), backend="rust", format_output=False)
    assert code.count(handle) == 1
    assert "query.initialize(" in code
    if local != "inline":
        assert "scene: AccelerationStructure" in code
        assert "query.initialize((&scene)," in code
    assert_generated_rust_smoke_compiles(code, tmp_path)


def test_address_constructor_follows_the_aliased_type_to_its_module():
    shader = (
        "use {module} as rt;"
        "use rt::AccelerationStructure as Scene;"
        "fn f(x: u64) {{ let s = unsafe {{ Scene::from_u64(x) }}; }}"
    )
    native = parse_and_generate(shader.format(module="spirv_std::ray_tracing"))
    other = parse_and_generate(shader.format(module="other::ray_tracing"))
    assert "accelerationStructureEXT(x)" in native
    assert "accelerationStructureEXT(" not in other


def test_address_constructor_respects_imports_and_user_types():
    result = parse_and_generate(
        "use spirv_std::ray_tracing::AccelerationStructure as Scene;"
        "fn f(x: u64) { let s = unsafe { Scene::from_u64(x) }; }"
    )
    assert "accelerationStructureEXT(x)" in result
    result = parse_and_generate(
        "struct AccelerationStructure { p: u32 } "
        "impl AccelerationStructure { fn from_u64(x: u64) -> u32 { 1 } } "
        "fn f(x: u64) -> u32 { AccelerationStructure::from_u64(x) }"
    )
    assert "return AccelerationStructure_from_u64(x);" in result
    assert "accelerationStructureEXT(x)" not in result


@pytest.mark.parametrize(
    "method, address", [("from_u64", "UVec2"), ("from_vec", "u64"), ("from_u64", "u32")]
)
def test_address_constructor_does_not_reinterpret_mismatched_operands(method, address):
    with pytest.raises(RustImportRefused, match="takes one"):
        parse_and_generate(
            f"fn f(x: {address}) {{ let s = unsafe {{ AccelerationStructure::{method}(x) }}; }}"
        )


@pytest.mark.parametrize(
    "operands", ["", "uint(1)", "vec2(1.0, 1.0)", "uvec2(1, 1), 0"]
)
def test_invalid_handle_conversions_are_refused(tmp_path, operands):
    path = tmp_path / "address.cgl"
    path.write_text(
        "shader main { compute { void main() { accelerationStructureEXT("
        + operands
        + "); } } }"
    )
    with pytest.raises(RustLoweringRefused, match="requires one uint64_t or uvec2"):
        crosstl.translate(str(path), backend="rust", format_output=False)
