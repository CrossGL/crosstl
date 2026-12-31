"""The values of ray tracing pipelines in Metal output, computed on the CPU.

``tests/fixtures/metal_ray_pipeline`` holds one pipeline as an HLSL library, a C++ stand-in for the part of Metal that
its translation uses, and a host that fills the pipeline's structures, traces random scenes and compares each pixel with
a tracer that follows the DirectX Raytracing specification. The GLSL shaders below are the same pipeline, one file for
each stage, so that shaders translated on their own must fit together.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

import crosstl

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "metal_ray_pipeline"

_COMMON = """#version 460
#extension GL_EXT_ray_tracing : require
#extension GL_EXT_ray_tracing_position_fetch : require
struct Payload { vec3 color; float distance; uint depth; uint any_hits; };
struct SphereHit { vec3 normal; uint which; };
struct CallData { vec3 value; uint kind; };
"""
_SCENE = "layout(binding = 0) uniform accelerationStructureEXT scene;\n"
_COLORS = "layout(std430, binding = 3) readonly buffer Colors { vec4 colors[]; };\n"

GLSL_STAGES = {
    "raygen.rgen": (
        _SCENE + """layout(std430, binding = 1) buffer Result { vec4 result[]; };
layout(std140, binding = 4) uniform Camera {
    vec4 origin; vec4 forward; uint flags; uint mask; uint miss_index; uint record_offset;
} camera;
layout(location = 0) rayPayloadEXT Payload p;
layout(location = 0) callableDataEXT CallData c;
void main() {
    uvec3 id = gl_LaunchIDEXT;
    uvec3 size = gl_LaunchSizeEXT;
    vec2 uv = (vec2(id.xy) + 0.5) / vec2(size.xy) * 2.0 - 1.0;
    p = Payload(vec3(0.0), 0.0, 0u, 0u);
    traceRayEXT(scene, camera.flags, camera.mask, camera.record_offset, 2, camera.miss_index, camera.origin.xyz, 0.001,
                normalize(camera.forward.xyz + vec3(uv, 0.0)), 1000.0, 0);
    c = CallData(p.color, 1u);
    executeCallableEXT(0, 0);
    result[id.y * size.x + id.x] = vec4(c.value, p.distance + 1000.0 * float(p.any_hits));
}
"""
    ),
    "sky.rmiss": (
        """layout(location = 0) rayPayloadInEXT Payload p;
layout(shaderRecordEXT, std430) readonly buffer SkyRecord { vec3 tint; float scale; } sky;
void main() {
    p.color = sky.tint * sky.scale * gl_WorldRayDirectionEXT.z;
    p.distance = -1.0 - float(p.depth);
}
"""
    ),
    "nothing.rmiss": (
        """layout(location = 0) rayPayloadInEXT Payload p;
void main() {
    p.color = vec3(1.0);
    p.distance = gl_RayTmaxEXT;
}
"""
    ),
    "triangle_hit.rchit": (
        _SCENE + _COLORS + """layout(location = 0) rayPayloadInEXT Payload p;
layout(location = 1) rayPayloadEXT Payload q;
hitAttributeEXT vec2 barycentrics;
vec3 shade(uint i, vec2 b) { return colors[i].xyz * (1.0 - b.x - b.y); }
void main() {
    p.color = shade(gl_PrimitiveID + 10 * gl_InstanceCustomIndexEXT + 100 * gl_GeometryIndexEXT, barycentrics)
        + vec3(gl_HitKindEXT, gl_InstanceID, gl_RayTminEXT) + gl_HitTriangleVertexPositionsEXT[1] * 0.25;
    p.distance = gl_HitTEXT;
    if (p.depth < 1u) {
        q = Payload(vec3(0.0), 0.0, p.depth + 1u, 0u);
        vec3 start = gl_ObjectToWorldEXT * vec4(gl_ObjectRayOriginEXT + gl_ObjectRayDirectionEXT * gl_HitTEXT, 1.0);
        traceRayEXT(scene, gl_RayFlagsOpaqueEXT, 0xff, 0, 2, 0, start, 0.01,
                    reflect(gl_WorldRayDirectionEXT, vec3(0.0, 1.0, 0.0)), 50.0, 1);
        p.color += q.color * 0.125;
        p.distance += q.distance * 0.0625;
    }
}
"""
    ),
    "sphere_hit.rchit": _COLORS + """layout(location = 0) rayPayloadInEXT Payload p;
hitAttributeEXT SphereHit a;
void main() {
    p.color = a.normal * colors[a.which].xyz + gl_WorldToObjectEXT * vec4(gl_WorldRayOriginEXT, 1.0);
    p.distance = gl_HitTEXT + float(gl_HitKindEXT);
}
""",
    "any_hit.rahit": _COLORS + """layout(location = 0) rayPayloadInEXT Payload p;
hitAttributeEXT vec2 barycentrics;
void main() {
    p.any_hits++;
    if (barycentrics.x > 0.5)
        ignoreIntersectionEXT;
    if (colors[gl_PrimitiveID].w > 0.9)
        terminateRayEXT;
}
""",
    "intersection.rint": (
        """layout(std430, binding = 2) readonly buffer Spheres { vec4 spheres[]; };
hitAttributeEXT SphereHit h;
void main() {
    vec4 s = spheres[gl_PrimitiveID];
    vec3 o = gl_ObjectRayOriginEXT - s.xyz;
    vec3 d = gl_ObjectRayDirectionEXT;
    float a = dot(d, d), b = dot(o, d), c = dot(o, o) - s.w * s.w;
    float discriminant = b * b - a * c;
    if (discriminant < 0.0)
        return;
    float t = (-b - sqrt(discriminant)) / a;
    h.normal = o + t * d;
    h.which = gl_PrimitiveID;
    if (!reportIntersectionEXT(t, 3u)) {
        t = (-b + sqrt(discriminant)) / a;
        h.normal = o + t * d;
        reportIntersectionEXT(t, 5u);
    }
}
"""
    ),
    "callable.rcall": (
        """layout(location = 0) callableDataInEXT CallData c;
void main() { c.value = c.value / (1.0 + float(c.kind)); }
"""
    ),
}
ENTRY_POINTS = {
    "raygen": "kernel_main",
    "sky": "miss_main",
    "nothing": "miss_main",
    "triangle_hit": "closesthit_main",
    "sphere_hit": "closesthit_main",
    "any_hit": "anyhit_main",
    "intersection": "intersection_main",
    "callable": "callable_main",
}
# A library keeps the names of its shaders.
LIBRARY_ENTRY_POINTS = {
    "raygen": "RayGeneration",
    "sky": "Sky",
    "nothing": "Nothing",
    "triangle_hit": "TriangleShade",
    "sphere_hit": "SphereShade",
    "any_hit": "Holes",
    "intersection": "SphereTest",
    "callable": "Tone",
}
_VECTOR = re.compile(r"\b((?:float|uint|int)[234])\(")
_FLOAT = re.compile(r"(?<![\w.])(\d+\.\d*(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)(?![\w.])")


def _as_cpp(metal):
    """``metal`` with the spellings that C++ lacks: ``float3(...)`` constructors, and literals that are ``float``."""
    text = re.sub(r"#include <[^>]*>", "", metal)
    text = re.sub(r"\[\[[a-z_]+(?:\([^()]*\))?\]\]", "", text)
    return _VECTOR.sub(r"vector_of<\1>(", _FLOAT.sub(r"\1f", text))


def _host_value(name):
    """What the host binds to the resource ``name``. The translation may give a GLSL block's name a suffix."""
    name = re.sub(r"_\d+$", "", name)
    return {
        "scene": "&scene",
        "camera": "Buffer{&camera}",
        "sky": "Buffer{&sky_record}",
    }.get(name.lower(), f"Buffer{{{name}.data()}}")


def _fill_resources(shaders):
    """Statements that give each stage its ``CrossGLRayResources``, by the names of the members."""
    lines = []
    for name, text in shaders.items():
        structure = re.search(r"struct CrossGLRayResources \{(.*?)\};", text, re.S)
        if structure is None:
            lines.append(f"int {name}_resources = 0;")
            continue
        lines.append(f"{name}::CrossGLRayResources {name}_resources{{}};")
        for declaration in structure[1].split(";")[:-1]:
            member = re.findall(r"\w+", declaration)[-1]
            lines.append(f"{name}_resources.{member} = {_host_value(member)};")
    return " ".join(lines)


def _dispatch(entry, kernel):
    """The call of the ray generation kernel ``entry`` for pixel ``x``, ``y``."""
    arguments = []
    for parameter in kernel.split("[[")[:-1]:
        name = re.findall(r"\w+", parameter)[-1]
        arguments.append(
            {
                "thread_position_in_grid": "uint3{x, y, 0}",
                "threads_per_grid": "uint3{8, 8, 1}",
                "crossgl_ray_pipeline": "pipeline",
            }.get(name)
            or _host_value(name)
        )
    return f"raygen::{entry}({', '.join(arguments)});"


def _run(tmp_path, shaders, entry_points):
    """Compile ``shaders``, namespace -> Metal text, with the host and return what it prints."""
    compiler = shutil.which("clang++")
    if compiler is None:
        pytest.skip("clang++ is not installed")
    kernel = re.search(
        rf"kernel void\s+{entry_points['raygen']}\((.*?\]\])\)\s*\{{",
        shaders["raygen"],
        re.S,
    )
    cpp = {name: _as_cpp(text) for name, text in shaders.items()}
    parts = ['#include "metal_on_cpu.h"']
    parts.extend(f"namespace {name} {{\n{text}\n}}" for name, text in cpp.items())
    parts.extend(
        f"namespace {name} = raygen;" for name in entry_points if name not in cpp
    )
    resources = _fill_resources(
        {name: cpp.get(name, cpp["raygen"]) for name in entry_points}
    )
    parts.append(f"#define FILL_RESOURCES {resources}")
    parts.append(f"#define DISPATCH {_dispatch(entry_points['raygen'], kernel[1])}")
    parts.extend(
        f"#define {name.upper()} {name}::{entry}"
        for name, entry in entry_points.items()
    )
    parts.append('#include "host.cpp"')
    source = tmp_path / "pipeline.cpp"
    source.write_text("\n".join(parts) + "\n", encoding="utf-8")
    program = tmp_path / "pipeline"
    build = subprocess.run(
        [compiler, "-std=c++17", "-O1", "-w", "-fno-strict-aliasing", f"-I{FIXTURES}"]
        + [str(source), "-o", str(program)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert build.returncode == 0, build.stderr[:4000]
    run = subprocess.run([str(program)], capture_output=True, text=True, timeout=120)
    return run.stdout


def _assert_same(report):
    found = re.search(
        r"(\d+) of (\d+) pixels differ, (\d+) hits, (\d+) any-hit calls", report
    )
    assert found, report
    wrong, pixels, hits, any_hits = map(int, found.groups())
    assert wrong == 0, report
    assert pixels == 12800
    assert hits > 1000 and any_hits > 100


def test_library_traces_what_the_reference_traces(tmp_path):
    metal = crosstl.translate(
        str(FIXTURES / "pipeline.hlsl"), backend="metal", format_output=False
    )
    _assert_same(_run(tmp_path, {"raygen": metal}, LIBRARY_ENTRY_POINTS))


# The trace of the ray generation shader in two steps. A value of the hit object that is wrong spoils the pixel.
HIT_OBJECT_TRACE = """
    dx::HitObject h = find(description, p);
    dx::HitObject empty;
    bool right = empty.IsNop() && !h.IsNop() && h.IsHit() != h.IsMiss()
        && h.GetRayFlags() == flags && h.GetRayTMin() == 0.001f && h.GetRayTCurrent() <= 1000.0f
        && all(h.GetWorldRayOrigin() == origin.xyz) && all(h.GetWorldRayDirection() == description.Direction);
    if (h.IsMiss()) {
        right = right && h.GetHitKind() == 0 && h.GetRayTCurrent() == 1000.0f && all(h.GetObjectRayOrigin() == origin.xyz)
            && h.GetShaderTableIndex() == miss_index;
        dx::HitObject miss = dx::HitObject::MakeMiss(flags, 1 - miss_index, description);
        miss.SetShaderTableIndex(h.GetShaderTableIndex());
        h = miss;
    } else {
        Payload q = { float3(0, 0, 0), 0, 2, 0 };
        dx::HitObject::Invoke(h, q);
        float3 there = h.GetObjectRayOrigin() + h.GetRayTCurrent() * h.GetObjectRayDirection();
        float3 same = h.GetWorldRayOrigin() + h.GetRayTCurrent() * h.GetWorldRayDirection();
        right = right && all(abs(mul(h.GetObjectToWorld3x4(), float4(there, 1)) - same) < 0.01);
        float3 color;
        float distance = h.GetRayTCurrent();
        if (h.GetHitKind() >= HIT_KIND_TRIANGLE_FRONT_FACE) {
            BuiltInTriangleIntersectionAttributes a;
            h.GetAttributes(a);
            color = shade(h.GetPrimitiveIndex() + 10 * h.GetInstanceID() + 100 * h.GetGeometryIndex(), a.barycentrics)
                + float3(h.GetHitKind(), h.GetInstanceIndex(), h.GetRayTMin());
        } else {
            SphereHit a;
            h.GetAttributes(a);
            color = a.normal * colors[a.which].xyz + mul(float4(h.GetWorldRayOrigin(), 1), h.GetWorldToObject4x3());
            distance += h.GetHitKind();
        }
        if (q.distance != 0)
            right = right && all(abs(q.color - color) < 0.001) && abs(q.distance - distance) < 0.001;
        uint index = h.GetShaderTableIndex();
        h.SetShaderTableIndex(index + 1);
        h.SetShaderTableIndex(index);
    }
    dx::MaybeReorderThread(h, h.GetInstanceIndex(), 4);
    if (h.IsMiss() || !(flags & RAY_FLAG_SKIP_CLOSEST_HIT_SHADER))
        dx::HitObject::Invoke(h, p);
    dx::HitObject::Invoke(empty, p);
    if (!right)
        p.distance = -1e6;
"""
FIND = """
dx::HitObject find(RayDesc description, inout Payload p)
{
    return dx::HitObject::TraceRay(scene, flags, mask, record_offset, 2, miss_index, description, p);
}

[shader("raygeneration")]
"""


def test_hit_objects_trace_what_the_reference_traces(tmp_path):
    source = (FIXTURES / "pipeline.hlsl").read_text(encoding="utf-8")
    for old, new in (
        (
            "    TraceRay(scene, flags, mask, record_offset, 2, miss_index, description, p);\n",
            HIT_OBJECT_TRACE,
        ),
        ('[shader("raygeneration")]\n', FIND),
        (
            "TriangleObjectPositions().p1 * 0.25",
            "TriangleObjectPositions().p1 * (p.depth == 2 ? 0.0 : 0.25)",
        ),
    ):
        assert source.count(old) == 1
        source = source.replace(old, new)
    path = tmp_path / "pipeline.hlsl"
    path.write_text(source, encoding="utf-8")
    metal = crosstl.translate(str(path), backend="metal", format_output=False)
    _assert_same(_run(tmp_path, {"raygen": metal}, LIBRARY_ENTRY_POINTS))


GLSL_TRACE = """hitObjectEXT h;
    hitObjectRecordEmptyEXT(h);
    hitObjectTraceRayEXT(h, scene, camera.flags, camera.mask, camera.record_offset, 2, camera.miss_index,
                         camera.origin.xyz, 0.001, normalize(camera.forward.xyz + vec3(uv, 0.0)), 1000.0, 0);
    reorderThreadEXT(h, hitObjectIsHitEXT(h) ? 1u : 0u, 1);
    if (hitObjectIsMissEXT(h) || (hitObjectGetRayFlagsEXT(h) & gl_RayFlagsSkipClosestHitShaderEXT) == 0u)
        hitObjectExecuteShaderEXT(h, 0);
"""


@pytest.mark.parametrize("hit_object", [False, True])
def test_shaders_translated_one_by_one_fit_together(tmp_path, hit_object):
    shaders = {}
    for file_name, source in GLSL_STAGES.items():
        if hit_object and file_name == "raygen.rgen":
            source, count = re.subn(
                r"traceRayEXT\(.*?\);\n", lambda _: GLSL_TRACE, source, flags=re.S
            )
            assert count == 1
            source = "#extension GL_EXT_shader_invocation_reorder : require\n" + source
        path = tmp_path / file_name
        path.write_text(_COMMON + source, encoding="utf-8")
        shaders[path.stem] = crosstl.translate(
            str(path), backend="metal", format_output=False
        )
    _assert_same(_run(tmp_path, shaders, ENTRY_POINTS))
