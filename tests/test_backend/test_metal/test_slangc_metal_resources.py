"""Textures and ray queries in the forms in which slangc writes HLSL's shadow lookups and inline ray tracing."""

import re

import pytest

import crosstl
from crosstl.backend.import_refusals import MetalImportRefused
from crosstl.backend.Metal.depth_views import MetalDepthViewError
from tools.coverage import validators

LANGUAGES = {
    "directx": "hlsl",
    "opengl": "glsl",
    "vulkan": "spirv",
    "slang": "slang",
    "wgsl": "wgsl",
}

SHADOWS = """#include <metal_stdlib>
using namespace metal;
struct Context { texture2d<float> shadows; sampler compare; };
float lit(texture2d<float, access::sample> t, sampler c, float3 p) {
  depth2d<float, access::sample> view;
  {
    auto ordinary = t;
    view = *(depth2d<float, access::sample> thread*)(&ordinary);
  }
  return view.sample_compare(c, p.xy, p.z, level(0));
}
float blockers(texture2d<float> t, sampler s, float2 p) {
  float4 near = t.gather(s, p, int2(0), metal::component(int(0)));
  return dot(near, float4(0.25)) + (t.sample(s, p, level(0))).x;
}
[[kernel]] void run(texture2d<float> shadows [[texture(0)]], texture2d<float> albedo [[texture(1)]],
    sampler c [[sampler(0)]], sampler s [[sampler(1)]], float4 device* out [[buffer(0)]],
    uint3 id [[thread_position_in_grid]]) {
  thread Context context;
  (&context)->shadows = shadows;
  (&context)->compare = c;
  float2 uv = float2(id.xy);
  float4 color = albedo.sample(s, uv, level(0)) + albedo.gather(s, uv, int2(0), metal::component(int(2)));
  *(out+id.x) = color * lit(context.shadows, context.compare, float3(uv, 0.5)) + blockers(shadows, s, uv);
}
"""

RAYS = """#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
raytracing::intersection_params params_of(uint flags) {
  raytracing::intersection_params params;
  if (flags & 1) params.force_opacity(raytracing::forced_opacity::opaque);
  if (flags & 16) params.set_triangle_cull_mode(raytracing::triangle_cull_mode::back);
  return params;
}
uint flags_of(raytracing::intersection_params params) {
  uint flags = 0;
  const auto forced = params.get_forced_opacity();
  if (forced == raytracing::forced_opacity::opaque) flags |= 1;
  if (params.get_triangle_cull_mode() == raytracing::triangle_cull_mode::back) flags |= 16;
  return flags;
}
struct Context { metal::raytracing::acceleration_structure<metal::raytracing::instancing> scene; float device* out; };
struct Desc { float3 origin; float near; float3 direction; float far; };
bool step(raytracing::intersection_query<raytracing::triangle_data, raytracing::instancing> thread* q) {
  bool more = ((q)->next());
  return more && !(*q).is_candidate_non_opaque_bounding_box();
}
float trace(float3 at, Context thread* context) {
  thread Desc desc;
  (&desc)->origin = at; (&desc)->direction = float3(0, 0, 1); (&desc)->near = 0.5f; (&desc)->far = 9.0f;
  thread raytracing::intersection_query<raytracing::triangle_data, raytracing::instancing> query;
  (&query)->reset({ (desc.origin), (desc.direction), (desc.near), (desc.far) }, (context->scene), (255U), params_of((17U)));
  while (step(&query)) { (&query)->commit_triangle_intersection(); }
  uint flags = flags_of((&query)->get_intersection_params());
  return ((&query)->get_committed_distance()) + float(flags);
}
[[kernel]] void run(uint3 id [[thread_position_in_grid]], float device* out [[buffer(1)]],
    metal::raytracing::acceleration_structure<metal::raytracing::instancing> scene [[buffer(0)]]) {
  thread Context context;
  (&context)->scene = scene;
  (&context)->out = out;
  *((&context)->out+id.x) = trace(float3(id), &context);
}
"""


def _translate(tmp_path, source, target):
    path = tmp_path / "source.metal"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


def _check(code, target):
    language = LANGUAGES[target]
    if not validators.available(language):
        pytest.skip(f"{validators.missing(language)} is not installed")
    verdict = validators.validate(language, code)
    assert verdict.accepted, validators.first_error(verdict.log, language)


@pytest.mark.parametrize("target", LANGUAGES)
def test_a_color_texture_read_as_a_depth_texture(tmp_path, target):
    code = _translate(tmp_path, SHADOWS, target)
    if target == "directx":
        assert "t.SampleCmpLevelZero(c, p.xy, p.z)" in code
        assert re.search(r"t\.Gather(?:Red)?\(s, p", code)
        assert re.search(r"albedo\.GatherBlue\(s, uv", code)
    if target == "wgsl":
        assert re.search(r"var shadows: texture_depth_2d;", code)
        assert re.search(r"var albedo: texture_2d<f32>;", code)
    _check(code, target)


def test_other_components_of_a_depth_texture_are_refused(tmp_path):
    source = SHADOWS.replace(
        "(t.sample(s, p, level(0))).x", "length(t.sample(s, p, level(0)))"
    )
    with pytest.raises(MetalDepthViewError, match="'blockers' reads texture 't'"):
        _translate(tmp_path, source, "directx")


# WGSL's ray queries are local variables only.
@pytest.mark.parametrize("target", sorted(set(LANGUAGES) - {"wgsl"}))
def test_a_ray_query_used_through_pointers(tmp_path, target):
    code = _translate(tmp_path, RAYS, target)
    assert "get_" not in code.replace("get_forced_opacity", "").replace(
        "get_triangle_cull_mode", ""
    )
    if target == "directx":
        assert re.search(r"bool step\w*\(inout RayQuery<0> q\)", code)
        assert "query.RayFlags()" in code
        assert re.search(r"query\.TraceRayInline\(\w+, params_of\(17u?\)\.flags", code)
    _check(code, target)


@pytest.mark.parametrize("method", ["gather_compare", "sample_compare"])
@pytest.mark.parametrize("texture, hint", [("2d", "as depth2d"), ("3d", "compare")])
def test_color_textures_do_not_compare(tmp_path, method, texture, hint):
    position = "float2(0.5)" if texture == "2d" else "float3(0.5)"
    source = tmp_path / "shader.metal"
    source.write_text(
        "#include <metal_stdlib>\nusing namespace metal;\n"
        f"fragment float4 shade(texture{texture}<float> t [[texture(0)]], sampler s [[sampler(0)]]) {{ "
        f"return float4(t.{method}(s, {position}, 0.5)); }}\n"
    )
    with pytest.raises(MetalImportRefused, match=f"only depth textures .*{hint}"):
        crosstl.translate(str(source), backend="wgsl")
