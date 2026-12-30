"""Metal's intersectors and intersection queries read as CrossGL inline ray queries."""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.backend.Metal.raytracing_library import (
    MetalRayTracingError,
    lower_raytracing_library,
)

INTERSECTOR = """
#include <metal_stdlib>
using namespace metal;
using namespace raytracing;

float3 sky(float3 ray) { return ray * 2.0; }

kernel void trace(uint2 tid [[thread_position_in_grid]],
                  instance_acceleration_structure scene [[buffer(0)]],
                  device float4* results [[buffer(1)]]) {
    ray ray;
    ray.origin = float3(float2(tid), 0);
    struct ray other = {float3(0), float3(0, 0, 1), 0.1f, 5.0f};
    intersector<triangle_data, instancing, world_space_data> i;
    i.accept_any_intersection(false);
    i.set_triangle_cull_mode(triangle_cull_mode::back);
    i.assume_geometry_type(geometry_type::triangle | geometry_type::bounding_box);
    typename intersector<triangle_data, instancing, world_space_data>::result_type hit;
    hit = i.intersect(ray, scene, 1);
    auto second = i.intersect(other, scene);
    if (hit.type == intersection_type::none) return;
    results[tid.x] = float4(hit.object_to_world_transform[3] + sky(ray.direction), second.distance);
}
"""

QUERY = """
#include <metal_stdlib>
using namespace metal;

template <typename T> T twice(T value) { return value * 2; }

kernel void trace(uint2 tid [[thread_position_in_grid]],
                  raytracing::acceleration_structure<raytracing::instancing> scene [[buffer(0)]],
                  device float4* results [[buffer(1)]]) {
    raytracing::ray r(float3(0), float3(0, 0, 1), 0.001);
    metal::raytracing::intersection_params params;
    params.accept_any_intersection(true);
    raytracing::intersection_query<raytracing::triangle_data, raytracing::instancing> q;
    q.reset(r, scene, 0xF, params);
    while (q.next()) {
        if (q.get_candidate_intersection_type() == raytracing::intersection_type::bounding_box)
            q.commit_bounding_box_intersection(q.get_ray_min_distance());
        else if (q.is_candidate_triangle_front_facing()) q.commit_triangle_intersection();
    }
    if (q.get_committed_intersection_type() != raytracing::intersection_type::none) {
        auto uv = q.get_committed_triangle_barycentric_coord();
        results[0] = float4(twice(q.get_committed_distance()), twice(uv), q.get_committed_instance_id());
    }
    if (tid.x > 3) q.reset(r, scene); else q.reset(r, scene, params);
    q.next();
    results[1] = q.get_committed_distance();
}
"""


def translate(source, tmp_path, target="cgl"):
    path = tmp_path / "trace.metal"
    path.write_text(source)
    return crosstl.translate(str(path), target, format_output=False)


def compact(text):
    return re.sub(r"\s+", " ", text)


def test_an_intersector_steps_a_query_to_its_end(tmp_path):
    output = compact(translate(INTERSECTOR, tmp_path))
    assert (
        "query.TraceRayInline(scene, self.flags, mask, metal_desc); while (query.Proceed()) {"
        " if (query.CandidateType() == 0u) { query.CommitNonOpaqueTriangleHit(); } }"
        in output
    )
    assert (
        "result.object_to_world_transform = query.CommittedObjectToWorld3x4();"
        in output
    )
    # The variable and the parameter called `ray` keep their name; a ray starts with Metal's defaults.
    assert (
        "metal_ray ray = crosstl_ctor_metal_ray_1(vec3(0.0f), vec3(0.0f), 0.0f,"
        in output
    )
    assert "vec3 sky(vec3 ray)" in output
    assert (
        "metal_ray other = crosstl_ctor_metal_ray_1(vec3(0), vec3(0, 0, 1), 0.1f, 5.0f);"
        in output
    )


def test_a_query_keeps_its_loop_and_reads(tmp_path):
    output = compact(translate(QUERY, tmp_path))
    for statement in (
        "while (q.Proceed()) {",
        "if (metal_intersection_type(q.CandidateType() + 1u) == metal_intersection_type::k_bounding_box) {",
        "q.CommitProceduralPrimitiveHit(float(q.RayTMin()));",
        "} else if (q.CandidateTriangleFrontFace()) { q.CommitNonOpaqueTriangleHit();",
        "if (metal_intersection_type(q.CommittedStatus()) != metal_intersection_type::k_none) {",
        "vec2 uv = vec2(q.CommittedTriangleBarycentrics());",
        "uint metal_mask = 0xF; q.TraceRayInline(scene, params.flags, metal_mask, metal_desc);",
        "uint metal_mask = 0xFFFFFFFFu; q.TraceRayInline(scene, 0u, metal_mask, metal_desc);",
    ):
        assert statement in output


@pytest.mark.parametrize("source", [INTERSECTOR, QUERY], ids=["intersector", "query"])
@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "metal"])
def test_the_output_compiles(source, target, tmp_path):
    output = translate(source, tmp_path, target)
    result = str(tmp_path / "output")
    tool, name, command = {
        "directx": ("dxc", "o.hlsl", ["-T", "cs_6_5", "-E", "CSMain", "-Fo", result]),
        "opengl": (
            "glslangValidator",
            "o.comp",
            ["-S", "comp", "--target-env", "vulkan1.2", "-o", result],
        ),
        "vulkan": ("spirv-as", "o.spvasm", ["--target-env", "vulkan1.1", "-o", result]),
        "metal": (
            "xcrun",
            "o.metal",
            ["-sdk", "macosx", "metal", "-std=metal3.0", "-o", result, "-c"],
        ),
    }[target]
    executable = shutil.which(tool)
    if executable is None:
        pytest.skip(f"{tool} is not installed")
    written = tmp_path / name
    written.write_text(output)
    subprocess.run([executable, *command, str(written)], check=True)


@pytest.mark.parametrize(
    ("setting", "flags"),
    [
        ("force_opacity(forced_opacity::non_opaque)", "~0x3u"),
        ("set_opacity_cull_mode(opacity_cull_mode::opaque)", "~0xC0u"),
        ("set_geometry_cull_mode(geometry_cull_mode::bounding_box)", "~0x300u"),
    ],
)
def test_settings_are_kept_as_ray_flags(setting, flags, tmp_path):
    source = INTERSECTOR.replace("i.accept_any_intersection(false)", f"i.{setting}")
    assert f"self.flags & ({flags})" in translate(source, tmp_path)


@pytest.mark.parametrize(
    ("before", "after", "reason"),
    [
        (
            "triangle_data, instancing, world_space_data",
            "triangle_data, instancing, instance_motion",
            "tag 'instance_motion'",
        ),
        (
            "triangle_data, instancing, world_space_data",
            "triangle_data",
            "traces a primitive acceleration structure",
        ),
        ("(ray, scene, 1)", "(ray, scene, 1, functions)", "no parameter of its own"),
        (
            "geometry_type::bounding_box",
            "geometry_type::sphere",
            "'geometry_type::sphere' has no CrossGL equivalent",
        ),
    ],
)
def test_what_a_query_cannot_do_is_refused(before, after, reason, tmp_path):
    assert before in INTERSECTOR
    with pytest.raises(MetalRayTracingError, match=reason):
        translate(INTERSECTOR.replace(before, after), tmp_path)


def test_unknown_query_functions_are_refused(tmp_path):
    source = QUERY.replace(
        "q.get_committed_distance()", "q.get_committed_curve_parameter()"
    )
    with pytest.raises(MetalRayTracingError, match="get_committed_curve_parameter"):
        translate(source, tmp_path)


@pytest.mark.parametrize(
    "source",
    [
        # Names of the library without its namespace, or declared by the source.
        "struct ray { float3 origin; }; float3 f(ray r) { return r.origin; }",
        "using namespace raytracing; struct ray { float3 origin; }; float3 f(ray r) { return r.origin; }",
        "using namespace raytracing; float3 f(float3 ray) { return ray * 2; }",
        "// raytracing::ray r;",
    ],
)
def test_other_uses_of_the_names_are_kept(source):
    assert lower_raytracing_library(source) == source


def test_line_numbers_are_kept():
    source = QUERY.replace("(r, scene, 0xF, params)", "(r,\n scene,\n 0xF, params)")
    lowered = lower_raytracing_library(source).split("\n")
    position = source.split("\n").index("    results[1] = q.get_committed_distance();")
    assert lowered[position] == "    results[1] = float(q.CommittedRayT());"


def test_the_instance_descriptor_is_declared(tmp_path):
    source = """
#include <metal_stdlib>
using namespace metal;
kernel void fill(uint i [[thread_position_in_grid]],
                 device MTLAccelerationStructureInstanceDescriptor* instances [[buffer(0)]],
                 constant float4x3& transform [[buffer(1)]]) {
    for (int column = 0; column < 4; ++column)
        instances[i].transformationMatrix[column] = packed_float3(transform[column]);
    instances[i].mask = 0xFF;
}
"""
    output = compact(translate(source, tmp_path, "metal"))
    assert (
        "{ packed_float3 transformationMatrix[4]; uint options; uint mask;"
        " uint intersectionFunctionTableOffset; uint accelerationStructureIndex; };"
        in output
    )
    # The instances are 16 words apart in GLSL too.
    assert "* 16u) + 13u)] = uint(255);" in translate(source, tmp_path, "opengl")


@pytest.mark.parametrize("target", ["directx", "metal"])
def test_simd_names_are_read_in_units_with_templates(target, tmp_path):
    source = """
#include <metal_stdlib>
#include <simd/simd.h>
using namespace metal;
template <typename T> T twice(T value) { return value * 2; }
kernel void k(device float4* results [[buffer(0)]]) {
    results[0] = twice(simd::float4(1.0));
    results[1] = twice(vector_float4(1.0));
}
"""
    output = translate(source, tmp_path, target)
    assert re.search(r"results\[1\] = twice_\w+\(float4\(1.0", output)
