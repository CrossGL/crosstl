"""The types of ray values: the built-in variables, the intrinsics and the methods of a ray query.

GLSL's functions return a hit's indices as ``int``, HLSL's and Slang's as ``uint``. HLSL cuts a longer vector where it
is used as a shorter one, and the other languages want the cut written out.
"""

import re

import pytest

import crosstl
from tools.coverage import validators

LANGUAGES = {"vulkan": "spirv", "directx": "hlsl", "opengl": "glsl"}

GLSL_HIT = """#version 460
#extension GL_EXT_ray_tracing : enable
layout(location = 0) rayPayloadInEXT vec4 p;
void main() {
  vec2 a = vec2(gl_LaunchIDEXT / 2u) + vec2(gl_LaunchSizeEXT) + vec2(gl_WorldRayOriginEXT);
  p = vec4(a, float(gl_WorldRayDirectionEXT), float((gl_PrimitiveID - 3) / 2));
  p.xy += vec2(-gl_ObjectRayDirectionEXT);
}
"""
HLSL_HIT = """struct Payload { float4 p; };
[shader("closesthit")]
void main(inout Payload payload, in BuiltInTriangleIntersectionAttributes attributes) {
  float2 b = WorldRayOrigin();
  float2 a = float2(DispatchRaysIndex() / 2u) + (float2)DispatchRaysDimensions() + b;
  payload.p = float4(a, (float)WorldRayDirection(), (PrimitiveIndex() - 3) / 2);
  payload.p.xy += (float2)(-ObjectRayDirection());
}
"""
GLSL_QUERY = """#version 460
#extension GL_EXT_ray_query : enable
layout(local_size_x = 1) in;
layout(binding = 0) uniform accelerationStructureEXT scene;
layout(std430, binding = 1) buffer Output { vec4 o[]; };
void main() {
  rayQueryEXT q;
  rayQueryInitializeEXT(q, scene, 0, 255, vec3(0), 0.0, vec3(0, 0, 1), 9.0);
  rayQueryProceedEXT(q);
  o[0].xy = vec2(rayQueryGetWorldRayOriginEXT(q));
  o[0].z = float((rayQueryGetIntersectionPrimitiveIndexEXT(q, true) - 3) / 2);
  o[0].w = float((rayQueryGetIntersectionInstanceCustomIndexEXT(q, false) - 3) / 2);
  o[1].x = float((rayQueryGetIntersectionInstanceIdEXT(q, true) - 3) / 2);
  o[1].y = float((rayQueryGetIntersectionGeometryIndexEXT(q, true) - 3) / 2);
}
"""
HLSL_QUERY = """RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float4> o : register(u1);
[numthreads(1, 1, 1)] void main() {
  RayDesc r;
  r.Origin = 0.0; r.Direction = float3(0, 0, 1); r.TMin = 0.0; r.TMax = 9.0;
  RayQuery<RAY_FLAG_NONE> q;
  q.TraceRayInline(scene, 0, 255, r);
  q.Proceed();
  float2 a = q.WorldRayOrigin();
  float front = q.CommittedTriangleFrontFace();
  o[0].xy = a + (float2)q.CandidateObjectRayOrigin();
  o[0].z = (float)q.CommittedObjectRayDirection() + front;
  o[0].w = any(q.CommittedInstanceID() != 0) ? 1.0 : 2.0;
  o[1].x = (q.CommittedPrimitiveIndex() - 3) / 2;
  o[1].y = (q.CandidateInstanceID() - 3) / 2;
}
"""
SLANG_QUERY = """RaytracingAccelerationStructure scene;
RWStructuredBuffer<float4> o;
vector<T, N> both<T : __BuiltinArithmeticType, let N : int>(vector<T, N> v) { return v + v; }
[shader("compute")] [numthreads(1, 1, 1)]
void main() {
  RayDesc r;
  r.Origin = 0.0; r.Direction = float3(0, 0, 1); r.TMin = 0.0; r.TMax = 9.0;
  RayQuery<RAY_FLAG_NONE> q;
  q.TraceRayInline(scene, 0, 255, r);
  q.Proceed();
  o[0].xyz = both(q.CommittedObjectRayOrigin());
}
"""
SLANG_HIT = """struct Payload { float4 p; };
vector<T, N> both<T : __BuiltinArithmeticType, let N : int>(vector<T, N> v) { return v + v; }
[shader("closesthit")]
void main(inout Payload payload, in BuiltInTriangleIntersectionAttributes attributes) {
  payload.p.xyz = both(WorldRayOrigin());
}
"""
PROGRAMS = {
    "hit.rchit": GLSL_HIT,
    "hit.hlsl": HLSL_HIT,
    "hit.slang": SLANG_HIT,
    "query.comp": GLSL_QUERY,
    "query.hlsl": HLSL_QUERY,
    "query.slang": SLANG_QUERY,
}


def _translate(tmp_path, name, target):
    path = tmp_path / name
    path.write_text(PROGRAMS[name], encoding="utf-8")
    return crosstl.translate(str(path), target, format_output=False)


@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl", "slang"])
@pytest.mark.parametrize("name", PROGRAMS)
def test_ray_values_give_valid_code(tmp_path, name, target):
    code = _translate(tmp_path, name, target)
    language = LANGUAGES.get(target, target)
    if validators.missing(language):
        pytest.skip(f"no compiler for {language}")
    stage = "closest-hit" if name.startswith("hit") else "compute"
    verdict = validators.validate(language, code, stage)
    assert verdict.accepted, verdict.log


@pytest.mark.parametrize("name", ["query.comp", "query.hlsl", "query.slang"])
def test_ray_queries_give_valid_wgsl(tmp_path, name):
    code = _translate(tmp_path, name, "wgsl")
    if validators.missing("wgsl"):
        pytest.skip("no compiler for wgsl")
    verdict = validators.validate("wgsl", code, "compute")
    assert verdict.accepted, verdict.log


@pytest.mark.parametrize("name", ["hit.rchit", "hit.hlsl"])
def test_metal_shortens_rays_to_the_vector_they_make(tmp_path, name):
    code = _translate(tmp_path, name, "metal")
    assert "float2((crossgl_ray.launch_id / 2u).xy)" in code
    assert "float2(crossgl_ray.launch_size.xy)" in code
    assert not re.search(r"float2\((?:crossgl_ray\.\w+|\(crossgl_ray[^.]*\))\)", code)
    assert "float(crossgl_ray.direction.x)" in code


def test_an_index_of_glsl_is_signed(tmp_path):
    code = _translate(tmp_path, "query.comp", "cgl")
    for method in (
        "CommittedPrimitiveIndex",
        "CandidateInstanceID",
        "CommittedInstanceIndex",
        "CommittedGeometryIndex",
    ):
        assert f"(int(q.{method}()) - 3) / 2" in code
    # GLSL's own functions return the ``int``.
    code = _translate(tmp_path, "query.comp", "opengl")
    assert "(rayQueryGetIntersectionPrimitiveIndexEXT(q, true) - 3) / 2" in code


def test_an_index_of_hlsl_is_unsigned(tmp_path):
    code = _translate(tmp_path, "query.hlsl", "opengl")
    index = "uint(rayQueryGetIntersectionPrimitiveIndexEXT(q, true))"
    assert f"({index} - 3) / 2" in code
    index = "uint(rayQueryGetIntersectionInstanceCustomIndexEXT(q, false))"
    assert f"({index} - 3) / 2" in code
