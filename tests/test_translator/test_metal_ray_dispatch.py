"""Ray generation launch values and ray flags on Metal, and the ray's state in hit and miss shaders.

A ray generation stage becomes a Metal ``kernel``. Its launch index and size (``gl_LaunchIDEXT``,
``DispatchRaysIndex()``, ``gl_LaunchSizeEXT``, ``DispatchRaysDimensions()``) and the GLSL ray flag constants were
printed verbatim, which MSL does not declare; a ``traceRayEXT`` naming a ``rayPayloadEXT`` variable lowered to an
``intersect`` call while the payload became a zero constant. See :mod:`crosstl.translator.semantics.metal_ray_dispatch`,
and ``test_metal_ray_pipeline.py`` for the pipelines that hit and miss shaders make.
"""

from __future__ import annotations

import re

import pytest

import crosstl
from crosstl.translator.semantics import MetalRayDispatchUnsupportedError
from tests.conformance.corpus import checks

GLSL_RAYGEN = """#version 460
#extension GL_EXT_ray_tracing : require
layout(binding = 1, set = 0, rgba8) uniform image2D image;
void main()
{
    uint flags = gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsSkipAABBEXT;
    vec2 uv = (vec2(gl_LaunchIDEXT.xy) + 0.5) / vec2(gl_LaunchSizeEXT.xy);
    imageStore(image, ivec2(gl_LaunchIDEXT.xy), vec4(uv, float(flags), 1.0));
}
"""

HLSL_RAYGEN = """RWTexture2D<float4> image : register(u0);
[shader("raygeneration")]
void main()
{
    uint2 id = DispatchRaysIndex().xy;
    uint2 size = DispatchRaysDimensions().xy;
    image[id] = float4(float2(id) / float2(size), 0.0, 1.0);
}
"""

CGL_RAYGEN = """
shader LaunchShader {
    image2D image @binding(1);
    ray_generation {
        void main() {
            uvec3 index = gl_LaunchIDEXT;
            vec2 uv = vec2(index.xy) / vec2(gl_LaunchSizeEXT.xy);
            imageStore(image, ivec2(index.xy), vec4(uv, 0.0, 1.0));
        }
    }
}
"""

GLSL_TRACED_PAYLOAD = """#version 460
#extension GL_EXT_ray_tracing : require
layout(binding = 0, set = 0) uniform accelerationStructureEXT topLevelAS;
layout(binding = 1, set = 0, rgba8) uniform image2D image;
layout(location = 0) rayPayloadEXT vec3 hitValue;
void main()
{
    vec2 uv = (vec2(gl_LaunchIDEXT.xy) + 0.5) / vec2(gl_LaunchSizeEXT.xy);
    traceRayEXT(topLevelAS, gl_RayFlagsOpaqueEXT, 0xff, 0, 0, 0, vec3(uv, 0.0), 0.001, vec3(0.0, 0.0, 1.0), 100.0, 0);
    imageStore(image, ivec2(gl_LaunchIDEXT.xy), vec4(hitValue, 1.0));
}
"""

GLSL_CLOSEST_HIT_LAUNCH = """#version 460
#extension GL_EXT_ray_tracing : require
layout(location = 0) rayPayloadInEXT vec3 hitValue;
void main() { hitValue = vec3(gl_LaunchIDEXT.xy, 0.0); }
"""

GLSL_HELPER_LAUNCH = """#version 460
#extension GL_EXT_ray_tracing : require
layout(binding = 1, set = 0, rgba8) uniform image2D image;
ivec2 pixel() { return ivec2(gl_LaunchIDEXT.xy); }
void main() { imageStore(image, pixel(), vec4(1.0)); }
"""

SOURCES = {
    "glsl": ("shader.rgen", GLSL_RAYGEN),
    "hlsl": ("shader.hlsl", HLSL_RAYGEN),
    "cgl": ("shader.cgl", CGL_RAYGEN),
}
LAUNCH_SPELLINGS = (
    "gl_LaunchIDEXT",
    "gl_LaunchSizeEXT",
    "gl_GlobalInvocationID",
    "DispatchRaysIndex",
    "DispatchRaysDimensions",
)


def translate(tmp_path, name, text, backend="metal"):
    path = tmp_path / name
    path.write_text(text)
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize("language", sorted(SOURCES))
def test_launch_values_become_kernel_grid_attributes(tmp_path, language):
    code = translate(tmp_path, *SOURCES[language])
    assert "kernel void" in code
    assert "uint3 thread_position_in_grid [[thread_position_in_grid]]" in code
    assert "uint3 threads_per_grid [[threads_per_grid]]" in code
    for spelling in LAUNCH_SPELLINGS:
        assert spelling not in code


@pytest.mark.parametrize("language", sorted(SOURCES))
def test_ray_generation_kernel_compiles(tmp_path, language):
    artifact = tmp_path / "out.metal"
    artifact.write_text(translate(tmp_path, *SOURCES[language]))
    verdict = checks.check(artifact, "metal", ["compute"])
    if verdict["verdict"] == "unavailable":
        pytest.skip("no metal checker installed")
    assert verdict["verdict"] == "accepted", verdict.get("log", "")


def test_glsl_ray_flags_become_their_values(tmp_path):
    code = translate(tmp_path, *SOURCES["glsl"])
    # gl_RayFlagsOpaqueEXT, gl_RayFlagsTerminateOnFirstHitEXT and gl_RayFlagsSkipAABBEXT (GL_EXT_ray_tracing 8.19).
    assert "1u | 4u | 512u" in code
    assert "gl_RayFlags" not in code


def test_traced_payload_reaches_the_shaders_of_the_records(tmp_path):
    code = translate(tmp_path, "shader.rgen", GLSL_TRACED_PAYLOAD)
    assert re.search(
        r"crossgl_trace_ray\(crossgl_ray, topLevelAS, 1u, (?:255u?|0xffu?), 0u?, 0u?, 0u?, .*, hitValue\);",
        code,
    ), code
    assert "constant CrossGLRayPipeline& crossgl_ray_pipeline [[buffer(" in code


def test_launch_value_outside_ray_generation_comes_with_the_ray(tmp_path):
    code = translate(tmp_path, "shader.rchit", GLSL_CLOSEST_HIT_LAUNCH)
    assert "float3(float2(crossgl_ray.launch_id.xy), 0.0)" in code
    assert "crossgl_ray = crossgl_incoming;" in code


def test_launch_value_in_helper_is_refused(tmp_path):
    with pytest.raises(MetalRayDispatchUnsupportedError) as caught:
        translate(tmp_path, "shader.rgen", GLSL_HELPER_LAUNCH)
    assert "helper 'pixel'" in caught.value.reason


@pytest.mark.parametrize(
    ("backend", "expected"),
    [("opengl", "gl_LaunchIDEXT"), ("directx", "DispatchRaysIndex()")],
)
def test_other_targets_keep_their_launch_spelling(tmp_path, backend, expected):
    code = translate(tmp_path, "shader.rgen", GLSL_RAYGEN, backend)
    assert expected in code
    assert "threads_per_grid" not in code


HLSL_CLOSEST_HIT_STATE = """struct Payload { float3 v; };
struct Attributes { float2 bary; };
[shader("closesthit")]
void main(inout Payload p, in Attributes attribs) {
    p.v = WorldRayDirection() * RayTCurrent() + float3(attribs.bary, 0.0);
}
"""

HLSL_CLOSEST_HIT_TRANSFORM = """struct Payload { float3 v; };
struct Attributes { float2 bary; };
[shader("closesthit")]
void main(inout Payload p, in Attributes attribs) {
    p.v = mul(float4(p.v, 1.0), WorldToObject4x3());
}
"""

GLSL_CLOSEST_HIT_STATE = """#version 460
#extension GL_EXT_ray_tracing : require
layout(location = 0) rayPayloadInEXT vec3 hitValue;
void main() { hitValue = gl_WorldRayDirectionEXT * gl_HitTEXT; }
"""


@pytest.mark.parametrize(
    ("name", "text", "spelling"),
    [
        (
            "shader.hlsl",
            HLSL_CLOSEST_HIT_STATE,
            "crossgl_ray.direction * crossgl_ray.distance",
        ),
        (
            "shader.hlsl",
            HLSL_CLOSEST_HIT_TRANSFORM,
            "float4(p.v, 1.0) * transpose(crossgl_ray.world_to_object)",
        ),
        (
            "shader.rchit",
            GLSL_CLOSEST_HIT_STATE,
            "crossgl_ray.direction * crossgl_ray.distance",
        ),
    ],
)
def test_ray_state_of_a_hit_shader_comes_with_the_ray(tmp_path, name, text, spelling):
    # The DXR intrinsics used to be printed verbatim, which MSL does not declare, and later refused.
    code = translate(tmp_path, name, text)
    assert spelling in code, code


def test_ray_state_keeps_its_spelling_on_hlsl(tmp_path):
    code = translate(tmp_path, "shader.hlsl", HLSL_CLOSEST_HIT_STATE, "directx")
    assert "WorldRayDirection()" in code and "RayTCurrent()" in code


HLSL_CLOSEST_HIT_TRIANGLE = """struct [raypayload] Payload {
    float4 color : read(caller) : write(closesthit, miss);
};
[shader("closesthit")]
void main(inout Payload payload, in BuiltInTriangleIntersectionAttributes attr) {
    payload.color = float4(attr.barycentrics, 0.0, 1.0);
}
"""

HLSL_ANY_HIT_TRIANGLE = """struct Payload { float2 bary; };
float2 weights(BuiltInTriangleIntersectionAttributes attr) {
    return attr.barycentrics * 0.5;
}
[shader("anyhit")]
void main(inout Payload payload, in BuiltInTriangleIntersectionAttributes attr) {
    payload.bary = weights(attr);
}
"""

SLANG_CLOSEST_HIT_TRIANGLE = """struct Payload { float4 color; };
[shader("closesthit")]
void main(inout Payload payload, in BuiltInTriangleIntersectionAttributes attr) {
    payload.color = float4(attr.barycentrics, 0.0, 1.0);
}
"""

TRIANGLE_ATTRIBUTES_STRUCT = re.compile(
    r"struct BuiltInTriangleIntersectionAttributes\s*\{\s*float2 barycentrics;\s*\};"
)


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("shader.hlsl", HLSL_CLOSEST_HIT_TRIANGLE),
        ("shader.hlsl", HLSL_ANY_HIT_TRIANGLE),
        ("shader.slang", SLANG_CLOSEST_HIT_TRIANGLE),
    ],
)
def test_triangle_hit_attributes_are_declared_for_a_hit_shader(tmp_path, name, text):
    # MSL has no BuiltInTriangleIntersectionAttributes; the HLSL name used to be printed undeclared.
    code = translate(tmp_path, name, text)
    assert code.count("struct BuiltInTriangleIntersectionAttributes") == 1
    declaration = TRIANGLE_ATTRIBUTES_STRUCT.search(code)
    assert declaration is not None, code
    entry = re.search(r"\[\[visible\]\] void \w+\(|\bCrossGLAnyHit \w+\(", code)
    assert declaration.start() < entry.start()
    assert "BuiltInTriangleIntersectionAttributes attr" in code
    artifact = tmp_path / "out.metal"
    artifact.write_text(code)
    verdict = checks.check(artifact, "metal", ["compute"])
    if verdict["verdict"] == "unavailable":
        pytest.skip("no metal checker installed")
    assert verdict["verdict"] == "accepted", verdict.get("log", "")


@pytest.mark.parametrize(
    "name, source, expression",
    [
        (
            "shader.rcall",
            """#version 460
#extension GL_EXT_ray_tracing : require
layout(location=0) callableDataInEXT vec3 color;
void main() {
    vec2 tile = vec2(gl_LaunchIDEXT / 8);
    color = vec3(tile, 1);
}
""",
            "float2((crossgl_ray.launch_id / 8).xy)",
        ),
        (
            "shader.rgen",
            GLSL_TRACED_PAYLOAD.replace(
                "ivec2(gl_LaunchIDEXT.xy)", "ivec2(gl_LaunchIDEXT / 16)"
            ),
            "int2((crossgl_ray.launch_id / 16).xy)",
        ),
        (
            "size.rcall",
            """#version 460
#extension GL_EXT_ray_tracing : require
layout(location=0) callableDataInEXT vec3 color;
void main() {
    vec2 size = vec2(gl_LaunchSizeEXT);
    float x = float(gl_LaunchIDEXT);
    color = vec3(size, x);
}
""",
            "float2(crossgl_ray.launch_size.xy)",
        ),
    ],
)
def test_narrow_ray_launch_vectors_after_arithmetic(tmp_path, name, source, expression):
    code = translate(tmp_path, name, source)
    assert expression in code
    if name == "size.rcall":
        assert "float(crossgl_ray.launch_id.x)" in code
    artifact = tmp_path / "out.metal"
    artifact.write_text(code, encoding="utf-8")
    verdict = checks.check(artifact, "metal", ["compute"])
    if verdict["verdict"] != "unavailable":
        assert verdict["verdict"] == "accepted", verdict.get("log", "")
