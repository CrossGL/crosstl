"""Metal traces that call intersection functions of a table, as inline ray queries with a table of functions."""

import json
import re

import pytest

import crosstl
from crosstl.backend.Metal.raytracing_library import (
    MetalRayTracingError,
    lower_raytracing_library,
)
from tools.coverage import validators

# Spheres in boxes, triangles with holes and a function that ends the search.
SCENE = """
#include <metal_stdlib>
using namespace metal;
using namespace raytracing;
struct Sphere { packed_float3 center; float radius; };
struct Payload { uint count; float3 color; };
struct BoxHit { bool accept [[accept_intersection]]; float distance [[distance]]; };
struct Verdict { bool ok [[accept_intersection]]; bool more [[continue_search]]; };
[[intersection(bounding_box, triangle_data, instancing)]]
BoxHit sphere(float3 origin [[origin]], float3 direction [[direction]], float near [[min_distance]], float far [[max_distance]],
              uint id [[primitive_id]], uint geometry [[geometry_id]], ray_data Payload& payload [[payload]],
              device const Sphere* spheres [[buffer(0)]]) {
  BoxHit hit; hit.accept = false; hit.distance = 0;
  Sphere s = spheres[id + geometry];
  float3 oc = origin - float3(s.center);
  float a = dot(direction, direction), b = 2 * dot(oc, direction), c = dot(oc, oc) - s.radius * s.radius;
  float disc = b * b - 4 * a * c;
  payload.count += 1;
  if (disc > 0) { hit.distance = (-b - sqrt(disc)) / (2 * a); hit.accept = hit.distance >= near && hit.distance <= far; }
  return hit;
}
[[intersection(triangle, triangle_data, instancing)]]
bool cutout(float2 uv [[barycentric_coord]], ray_data Payload& payload [[payload]], constant float& limit [[buffer(1)]]) {
  payload.count += 100;
  return uv.x > limit;
}
[[intersection(triangle, triangle_data, instancing)]]
Verdict first(float d [[distance]], uint i [[user_instance_id]]) { Verdict v; v.ok = d > 0.5f; v.more = i == 0; return v; }
kernel void trace(instance_acceleration_structure scene [[buffer(0)]],
                  intersection_function_table<triangle_data, instancing> functions [[buffer(1)]],
                  device float4* o [[buffer(2)]], constant ray* rays [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  intersector<triangle_data, instancing> tracer;
  Payload p; p.count = 0; p.color = float3(1);
  auto hit = tracer.intersect(rays[i], scene, 0xFF, functions, p);
  o[i] = float4(hit.distance, float(uint(hit.type)), float(p.count), float(hit.primitive_id));
}
"""

# Every input that a query reports, a table that a helper traces with, and tags in different orders.
INPUTS = """
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
struct Hit { float place [[distance]]; bool yes [[accept_intersection]]; bool more [[continue_search]]; };
struct Ray { packed_float3 origin; packed_float3 direction; };
[[intersection(bounding_box, raytracing::instancing, raytracing::world_space_data, raytracing::triangle_data)]]
Hit box(float3 origin [[origin]], float3 direction [[direction]], float3 wo [[world_space_origin]], float3 wd [[world_space_direction]],
        float4x3 to_world [[object_to_world_transform]], float4x3 to_object [[world_to_object_transform]], bool opaque [[opaque]],
        uint geometry [[geometry_intersection_function_table_offset]], uint instance [[instance_intersection_function_table_offset]],
        uint number [[instance_id]], uint own [[user_instance_id]], device float* log [[buffer(0)]], constant float* sizes [[buffer(1)]]) {
  float3 back = to_world * float4(origin, 1) - wo + to_object * float4(wd, 0) - direction;
  Hit h; h.place = (-origin.z - sizes[geometry]) / direction.z;
  h.yes = !opaque || own == 5; h.more = true;
  log[0] = max(log[0], length(back)); log[1] = float(instance * 100 + number * 10 + own);
  return h;
}
[[intersection(triangle, raytracing::instancing, raytracing::triangle_data, raytracing::world_space_data)]]
bool face(bool front [[front_facing]], float d [[distance]], float far [[max_distance]], ushort id [[primitive_id]], device float* log [[buffer(0)]]) {
  log[2] = float(id); return front || d > far;
}
float closest(raytracing::ray r, raytracing::instance_acceleration_structure scene, thread raytracing::intersector<raytracing::instancing, raytracing::triangle_data, raytracing::world_space_data>& tracer,
              raytracing::intersection_function_table<raytracing::instancing, raytracing::triangle_data, raytracing::world_space_data> t, uint mask) {
  if (is_null_intersection_function_table(t) || t.size() == 0) return -1;
  return tracer.intersect(r, scene, mask, t).distance;
}
kernel void trace(raytracing::instance_acceleration_structure scene [[buffer(0)]],
                  raytracing::intersection_function_table<raytracing::triangle_data, raytracing::world_space_data, raytracing::instancing> table [[buffer(1)]],
                  device float* o [[buffer(2)]], const device Ray* rays [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  raytracing::ray r(rays[i].origin, rays[i].direction, 0.5f);
  raytracing::intersector<raytracing::instancing, raytracing::triangle_data, raytracing::world_space_data> tracer;
  o[i * 2] = closest(r, scene, tracer, table, 7);
  tracer.accept_any_intersection(true);
  auto any = tracer.intersect(r, scene, table);
  o[i * 2 + 1] = float(any.type == raytracing::intersection_type::none);
}
"""

LANGUAGES = {
    "directx": "hlsl",
    "opengl": "glsl",
    "vulkan": "spirv",
    "wgsl": "wgsl",
    "slang": "slang",
}


def translate(source, tmp_path, target="cgl"):
    path = tmp_path / "trace.metal"
    path.write_text(source)
    return crosstl.translate(str(path), target, format_output=False)


def compact(text):
    return re.sub(r"\s+", " ", text)


@pytest.mark.parametrize("source", [SCENE, INPUTS], ids=["scene", "inputs"])
@pytest.mark.parametrize("target", LANGUAGES)
def test_the_output_compiles(source, target, tmp_path):
    if target == "wgsl":
        # naga does not report whether a candidate box is opaque.
        source = source.replace("bool opaque [[opaque]],", "")
        source = source.replace("!opaque || own == 5", "own != 5")
    code = translate(source, tmp_path, target)
    language = LANGUAGES[target]
    if not validators.available(language):
        pytest.skip(f"needs the {language} compiler")
    verdict = validators.validate(language, code)
    assert verdict.accepted, verdict.log


def test_a_query_asks_the_function_at_the_place_of_the_candidate(tmp_path):
    code = compact(translate(SCENE, tmp_path))
    place = "query.CandidateInstanceContributionToHitGroupIndex() + query.CandidateGeometryIndex()"
    for text in (
        f"uint place = {place};",
        # An empty place accepts a triangle and passes over a box.
        "if (functions[place] == nullptr) { if (is_triangle) { query.CommitNonOpaqueTriangleHit(); } continue; }",
        "metal_verdict verdict = functions[place](candidate, payload, buffer0, buffer1);",
        "verdict.place >= traced.min_distance && verdict.place <= farthest",
        "if ((!verdict.go_on)) { query.Abort(); }",
        "metal_verdict sphere(metal_candidate candidate, inout thread Payload payload",
        "scene, 0xFF, functions, p, functions_spheres, functions_limit)",
    ):
        assert text in code


def test_the_buffers_of_the_table_are_buffers_of_the_kernel(tmp_path):
    code = compact(lower_raytracing_library(SCENE))
    assert "device const Sphere* functions_spheres [[buffer(4)]]" in code
    assert "constant float& functions_limit [[buffer(5)]]" in code
    code = compact(lower_raytracing_library(INPUTS))
    # Both functions log into the table's buffer 0.
    assert code.count("device float* table_log [[buffer(4)]]") == 1
    assert "constant float* table_sizes [[buffer(5)]]" in code
    assert "closest(r, scene, tracer, table, table_log, table_sizes, 7)" in code


def test_the_host_reads_the_numbers_of_the_functions(tmp_path):
    line = translate(SCENE, tmp_path, "directx").splitlines()[0]
    assert json.loads(line.partition(": ")[2])["tables"] == [
        {
            "entryPoint": "trace",
            "name": "functions",
            "functions": ["sphere", "cutout", "first"],
        }
    ]


def test_line_numbers_are_kept():
    lowered = lower_raytracing_library(SCENE).splitlines()
    for number, line in enumerate(SCENE.splitlines()):
        if "uint(hit.type)" in line or "float3 oc" in line or line.startswith("struct"):
            assert lowered[number].startswith(line.split("[[")[0].rstrip())


def test_two_tables_keep_their_functions_apart(tmp_path):
    source = SCENE.replace(
        "device float4* o [[buffer(2)]]",
        "raytracing::intersection_function_table<triangle_data, instancing, world_space_data> others [[buffer(7)]],\n"
        "device float4* o [[buffer(2)]]",
    ).replace(
        "  o[i] =",
        "  intersector<triangle_data, instancing, world_space_data> second;\n"
        "  if (second.intersect(rays[i], scene, others).type == intersection_type::none) p.count += 1000;\n  o[i] =",
    )
    source += """
[[intersection(triangle, world_space_data, triangle_data, instancing)]]
bool other(float3 at [[world_space_origin]], constant float& scale [[buffer(0)]]) { return at.x * scale > 0; }
"""
    line, _, code = translate(source, tmp_path, "directx").partition("\n")
    tables = json.loads(line.partition(": ")[2])["tables"]
    assert [table["functions"] for table in tables] == [
        ["sphere", "cutout", "first"],
        ["other"],
    ]
    if validators.available("hlsl"):
        verdict = validators.validate("hlsl", code)
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize(
    ("before", "after", "reason"),
    [
        (
            "uint i [[user_instance_id]]",
            "const device void* i [[primitive_data]]",
            r"'first' is '\[\[primitive_data\]\]'",
        ),
        ("uint i [[user_instance_id]]", "uint i", "has no attribute"),
        (
            "bool cutout(float2 uv [[barycentric_coord]], ray_data Payload&",
            "bool cutout(float2 uv [[barycentric_coord]], ray_data float&",
            "take payloads of the types 'Payload' and 'float'",
        ),
        ("functions, p)", "functions)", "passes none"),
        ("functions, p)", "functions, 0.5f, p)", "takes a ray"),
        ("bool ok [[accept_intersection]]", "bool ok", "accept_intersection"),
        (
            "intersection_function_table<triangle_data, instancing>",
            "intersection_function_table<instancing>",
            "no intersection function of this program has the tags",
        ),
    ],
)
def test_what_a_query_cannot_ask_is_refused(before, after, reason, tmp_path):
    assert before in SCENE
    source = SCENE.replace(before, after).replace("payload.count += 100;", "")
    with pytest.raises(MetalRayTracingError, match=reason):
        translate(source, tmp_path)


def test_functions_that_no_trace_calls_stay_stages(tmp_path):
    source = SCENE.replace("0xFF, functions, p)", "0xFF)")
    code = translate(source, tmp_path)
    assert code.count("ray_intersection {") == 3
    assert "metal_verdict" not in code


def test_metal_does_not_tell_the_place_of_a_candidate(tmp_path):
    with pytest.raises(Exception, match="intersection function table offset"):
        translate(SCENE, tmp_path, "metal")
