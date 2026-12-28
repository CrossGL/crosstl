"""Ray tracing stages in WGSL, with wgpu's extension ``wgpu_ray_tracing_pipeline``."""

import pytest

import crosstl
from crosstl.translator.semantics.wgsl_ray_stages import WgslRayStageUnsupportedError
from tools.coverage import validators

GENERATION = """struct Payload { float4 color; uint depth; };
RaytracingAccelerationStructure scene : register(t0);
RWTexture2D<float4> img : register(u0);
[shader("raygeneration")]
void rg() {
  RayDesc r; uint3 id = DispatchRaysIndex(); r.Origin = float3(id.xy, 0); r.Direction = float3(0,0,1); r.TMin = 0.001; r.TMax = 100;
  Payload p; p.color = 0; p.depth = 0;
  TraceRay(scene, RAY_FLAG_FORCE_OPAQUE, 0xff, 0, 0, 0, r, p);
  img[id.xy] = p.color / DispatchRaysDimensions().x;
}"""
CLOSEST_HIT = """struct Payload { float4 color; uint depth; };
RaytracingAccelerationStructure scene : register(t0);
[shader("closesthit")]
void ch(inout Payload p, in BuiltInTriangleIntersectionAttributes a) {
  p.color = float4(WorldRayOrigin() + WorldRayDirection() * RayTCurrent(), PrimitiveIndex() + InstanceID() + InstanceIndex() + GeometryIndex());
  if (HitKind() == HIT_KIND_TRIANGLE_FRONT_FACE) p.color.xyz = mul(ObjectToWorld3x4(), float4(ObjectRayOrigin(),1)) + mul(float4(1,2,3,1), WorldToObject4x3());
  if (p.depth < 2) { RayDesc r = { p.color.xyz, 0.1, float3(0,1,0), 10.0 }; Payload q = p; q.depth++; TraceRay(scene, 0, 0xff, 0, 0, 0, r, q); p.color += q.color; }
}"""
MISS = """#version 460
#extension GL_EXT_ray_tracing : require
struct P { vec4 c; };
layout(location=0) rayPayloadInEXT P p;
layout(location=1) rayPayloadEXT P q;
layout(binding=0) uniform accelerationStructureEXT tlas;
layout(binding=1) uniform samplerCube env;
void main(){ p.c = texture(env, gl_WorldRayDirectionEXT); traceRayEXT(tlas, gl_RayFlagsOpaqueEXT|gl_RayFlagsTerminateOnFirstHitEXT, 0xff, 0,0,0, vec3(0), gl_RayTminEXT, gl_WorldRayDirectionEXT, gl_RayTmaxEXT, 1); p.c += q.c; }"""


def _translate(tmp_path, source, suffix, stage, target="wgsl"):
    path = tmp_path / f"probe{suffix}"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    if target == "wgsl" and validators.available("wgsl"):
        verdict = validators.validate("wgsl", code, stage)
        assert verdict.accepted, verdict.log + code
    return code


def test_ray_generation(tmp_path):
    code = _translate(tmp_path, GENERATION, ".hlsl", "raygen")
    assert "enable wgpu_ray_tracing_pipeline;" in code
    assert "enable wgpu_ray_query;" not in code
    assert "@ray_generation\n" in code
    assert "var<ray_payload> crossgl_ray_payload: Payload;" in code
    assert "&crossgl_ray_payload);" in code
    # The extension declares a structure RayDesc, so the program's own has another name.
    assert "struct RayDesc" not in code


def test_closest_hit(tmp_path):
    code = _translate(tmp_path, CLOSEST_HIT, ".hlsl", "closesthit")
    assert "@closest_hit\n@incoming_payload(p)\n" in code
    assert "var<incoming_ray_payload> p: Payload;" in code
    assert "@builtin(object_to_world) object_to_world: mat4x3<f32>" in code
    assert "transpose(world_to_object)" in code
    assert "hit_kind == 254u" in code


def test_miss_shader_reads_level_0(tmp_path):
    code = _translate(tmp_path, MISS, ".rmiss", "miss")
    assert "@miss\n@incoming_payload(p)\n" in code
    assert "textureSampleLevel(env, env_sampler, world_ray_direction, 0.0)" in code
    assert "&q);" in code


@pytest.mark.parametrize(
    "source, suffix, old, new, detail",
    [
        (GENERATION, ".hlsl", "0xff, 0, 0, 0", "0xff, 0, 0, 1", "miss shader index"),
        (GENERATION, ".hlsl", "0xff, 0, 0, 0", "0xff, id.x, 0, 0", "group offset"),
        (CLOSEST_HIT, ".hlsl", "p.depth < 2", "a.barycentrics.x < 0.5", "barycentrics"),
        (
            CLOSEST_HIT,
            ".hlsl",
            "p.depth < 2",
            "RayFlags() == 0",
            "the flags of the ray",
        ),
    ],
)
def test_what_naga_lacks_is_refused(tmp_path, source, suffix, old, new, detail):
    assert old in source
    with pytest.raises(WgslRayStageUnsupportedError, match=detail):
        _translate(tmp_path, source.replace(old, new), suffix, "")


def test_an_any_hit_shader_that_ignores_hits_is_refused(tmp_path):
    source = """struct P { float t; };
[shader("anyhit")] void main(inout P p, in BuiltInTriangleIntersectionAttributes a) { p.t = 1.0; IgnoreHit(); }"""
    with pytest.raises(WgslRayStageUnsupportedError, match="only traceRay"):
        _translate(tmp_path, source, ".hlsl", "")


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "slang"])
def test_hit_kind_constants(tmp_path, target):
    code = _translate(tmp_path, CLOSEST_HIT, ".hlsl", "closesthit", target)
    names = ("HIT_KIND_TRIANGLE_FRONT_FACE", "FrontFacingTriangleEXT", " 254")
    assert any(name in code for name in names)
