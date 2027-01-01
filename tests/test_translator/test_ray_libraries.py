"""DXR libraries: every ray tracing shader of a program in one file, as ``dxc -T lib_6_3`` takes them."""

import re

import pytest

import crosstl
from tools.coverage import validators

LIBRARY = """struct Radiance { float3 Colour; float Distance; uint Seed; };
struct Shadow { float Visible; };
struct Attributes { float2 Barycentrics; };
RaytracingAccelerationStructure Scene : register(t0);
RWTexture2D<float4> Output : register(u0);
[shader("raygeneration")] void RayGen() {
    RayDesc r; r.Origin = float3(DispatchRaysIndex().xy, 0); r.Direction = float3(0, 0, 1); r.TMin = 0; r.TMax = 100;
    Radiance p = (Radiance)0; TraceRay(Scene, RAY_FLAG_NONE, 0xff, 0, 1, 0, r, p);
    Output[DispatchRaysIndex().xy] = float4(p.Colour, p.Distance);
}
float Lit(float3 origin) {
    RayDesc r; r.Origin = origin; r.Direction = float3(0, 1, 0); r.TMin = 0.01; r.TMax = 1000;
    Shadow p = { 0 }; TraceRay(Scene, RAY_FLAG_SKIP_CLOSEST_HIT_SHADER, 0xff, 0, 1, 1, r, p); return p.Visible;
}
[shader("closesthit")] void Hit(inout Radiance p, in Attributes a) {
    p.Colour = float3(a.Barycentrics, 1) * Lit(WorldRayOrigin() + WorldRayDirection() * RayTCurrent());
    p.Distance = RayTCurrent();
}
[shader("closesthit")] void Mirror(inout Radiance p, in Attributes a) {
    RayDesc r; r.Origin = WorldRayOrigin(); r.Direction = -WorldRayDirection(); r.TMin = 0.01; r.TMax = 10;
    TraceRay(Scene, RAY_FLAG_NONE, 0xff, 0, 1, 0, r, p); p.Colour *= a.Barycentrics.x;
}
[shader("anyhit")] void Alpha(inout Radiance p, Attributes a) { p.Seed++; if (a.Barycentrics.x < 0.5) IgnoreHit(); }
[shader("miss")] void Sky(inout Radiance p) { p.Colour = WorldRayDirection(); { float p = 1; } p.Distance = -1; }
[shader("miss")] void Unshadowed(inout Shadow p) { p.Visible = 1; }
[shader("intersection")] void Box() { Attributes a; a.Barycentrics = 0.25; ReportHit(3.0, 0, a); }
"""
STAGES = {
    "RayGen": ("RayGenerationKHR", "raygeneration", "ray-generation"),
    "Hit": ("ClosestHitKHR", "closesthit", "closest-hit"),
    "Mirror": ("ClosestHitKHR", "closesthit", "closest-hit"),
    "Alpha": ("AnyHitKHR", "anyhit", "any-hit"),
    "Sky": ("MissKHR", "miss", "miss"),
    "Unshadowed": ("MissKHR", "miss", "miss"),
    "Box": ("IntersectionKHR", "intersection", "intersection"),
}


def _file(tmp_path, source=LIBRARY):
    path = tmp_path / "library.hlsl"
    path.write_text(source)
    return str(path)


def _accepted(language, code, stage):
    if validators.missing(language):
        pytest.skip(f"no {language} compiler")
    result = validators.validate(language, code, stage)
    assert result.accepted, f"{result.log}\n{code}"


def _entry_points(code):
    """The name, execution model and interface of each entry point of a SPIR-V module."""
    return {
        name: (model, set(interface.split()))
        for model, name, interface in re.findall(
            r'OpEntryPoint (\w+) %\w+ "(\w+)"(.*)', code
        )
    }


def test_a_library_is_one_spirv_module(tmp_path):
    code = crosstl.translate(_file(tmp_path), "vulkan")
    entries = _entry_points(code)
    assert {name: model for name, (model, _) in entries.items()} == {
        name: model for name, (model, _, _) in STAGES.items()
    }
    # An entry point may name one incoming payload and one attribute variable (VUID-StandaloneSpirv-04700).
    classes = dict(
        re.findall(r"(%\w+) = OpVariable %\w+ (\w*(?:Payload|Attribute)KHR)", code)
    )
    for name, (_model, interface) in entries.items():
        used = sorted(classes[item] for item in interface if item in classes)
        expected = {
            "RayGen": ["RayPayloadKHR"],
            "Hit": ["HitAttributeKHR", "IncomingRayPayloadKHR", "RayPayloadKHR"],
            "Mirror": ["HitAttributeKHR", "IncomingRayPayloadKHR", "RayPayloadKHR"],
            "Alpha": ["HitAttributeKHR", "IncomingRayPayloadKHR"],
            "Sky": ["IncomingRayPayloadKHR"],
            "Unshadowed": ["IncomingRayPayloadKHR"],
            "Box": ["HitAttributeKHR"],
        }
        assert used == expected[name], name
    _accepted("spirv", code, "closest-hit")


@pytest.mark.parametrize(
    "scene_type", ["accelerationStructureEXT", "RaytracingAccelerationStructure"]
)
def test_a_trace_helper_keeps_the_scene_variable_in_the_entry_interface(
    tmp_path, scene_type
):
    source = """
    shader SceneTrace {
        SCENE_TYPE scene @binding(2);
        struct Payload { float distance; };
        struct Attributes { vec2 bary; };
        void trace(RaytracingAccelerationStructure handle, RayDesc ray, inout Payload p) {
            TraceRay(handle, 0, 255, 0, 1, 0, ray, p);
        }
        ray_generation {
            void main() {
                RayDesc ray;
                ray.Origin = vec3(0); ray.Direction = vec3(0, 0, 1);
                ray.TMin = 0; ray.TMax = 10;
                Payload p; p.distance = 0;
                trace(scene, ray, p);
            }
        }
        ray_intersection {
            void main() {
                Attributes a; a.bary = vec2(0);
                bool hit = ReportHit(1.0, 0, a);
            }
        }
    }
    """
    path = tmp_path / "scene.cgl"
    path.write_text(source.replace("SCENE_TYPE", scene_type))
    code = crosstl.translate(str(path), "vulkan", format_output=False)
    assert code.count("OpTypeAccelerationStructureKHR") == 1
    assert "OpTraceRayKHR" in code and "OpReportIntersectionKHR" in code
    (scene,) = re.findall(r"OpDecorate (%\w+) Binding 2$", code, re.M)
    (payload,) = re.findall(r"(%\w+) = OpVariable %\w+ RayPayloadKHR$", code, re.M)
    (attribute,) = re.findall(r"(%\w+) = OpVariable %\w+ HitAttributeKHR$", code, re.M)
    # Both entry points are named main. Only the first reads the scene. The loaded handle is not an interface.
    interfaces = dict(re.findall(r'OpEntryPoint (\w+) %\w+ "main"(.*)', code))
    assert set(interfaces["RayGenerationKHR"].split()) == {scene, payload}
    assert set(interfaces["IntersectionKHR"].split()) == {attribute}
    _accepted("spirv", code, "ray-generation")


@pytest.mark.parametrize("target, language", [("opengl", "glsl"), ("vulkan", "spirv")])
def test_each_shader_of_a_library_can_be_chosen(tmp_path, target, language):
    shaders = crosstl.translate_entries(
        _file(tmp_path), target, list(STAGES), format_output=False
    )
    assert list(shaders) == list(STAGES)
    for name, code in shaders.items():
        if target == "opengl":
            assert code.count("rayPayloadInEXT ") == (name not in ("RayGen", "Box"))
        _accepted(language, code, STAGES[name][2])


def test_shaders_of_different_stages_share_one_glsl_file(tmp_path):
    dropped = r"\[shader[^\n]* void (Mirror|Unshadowed|Box)\(.*?\}\n(?=\[|$)"
    source = re.sub(dropped, "", LIBRARY, flags=re.DOTALL)
    code = crosstl.translate(_file(tmp_path, source), "opengl", format_output=False)
    for name in ("RayGen", "Hit", "Alpha", "Sky"):
        _accepted("glsl", code, STAGES[name][2])


def test_glsl_has_one_shader_of_a_stage(tmp_path):
    with pytest.raises(ValueError, match="2 ray_closest_hit entry points"):
        crosstl.translate(_file(tmp_path), "opengl")


@pytest.mark.parametrize("target, language", [("directx", "hlsl"), ("slang", "slang")])
def test_the_exports_of_a_library_keep_their_names(tmp_path, target, language):
    # A state object names the shaders of a library by these.
    code = crosstl.translate(_file(tmp_path), target, format_output=False)
    exports = dict(
        reversed(match)
        for match in re.findall(r'\[shader\("(\w+)"\)\]\s*void (\w+)\(', code)
    )
    assert exports == {name: stage for name, (_, stage, _) in STAGES.items()}
    _accepted(language, code, "closest-hit")


def test_wgsl_names_the_payload_of_each_shader(tmp_path):
    source = """struct P { float3 c; float t; };
RaytracingAccelerationStructure Scene : register(t0); RWTexture2D<float4> Output : register(u0);
[shader("raygeneration")] void RayGen() {
    RayDesc r; r.Origin = 0; r.Direction = float3(0, 0, 1); r.TMin = 0; r.TMax = 100;
    P p = (P)0; TraceRay(Scene, RAY_FLAG_NONE, 0xff, 0, 0, 0, r, p); Output[DispatchRaysIndex().xy] = float4(p.c, p.t);
}
[shader("closesthit")] void Hit(inout P p, in BuiltInTriangleIntersectionAttributes a) { p.c = 1; p.t = RayTCurrent(); }
[shader("miss")] void Sky(inout P p) { p.c = WorldRayDirection(); p.t = -1; }
[shader("miss")] void Black(inout P q) { q.c = 0; q.t = -1; }"""
    code = crosstl.translate(_file(tmp_path, source), "wgsl", format_output=False)
    shaders = re.findall(
        r"@incoming_payload\((\w+)\)\s*fn (\w+)\(.*?\{(.*?)\}", code, re.DOTALL
    )
    assert len(shaders) == 3
    assert len({payload for payload, _, _ in shaders}) == 3
    for payload, name, body in shaders:
        assert f"{payload}.t = " in body, name
    _accepted("wgsl", code, "miss")


def test_an_intersection_shader_reports_one_type_of_attributes(tmp_path):
    source = """struct A { float2 a; }; struct B { float3 b; };
[shader("intersection")] void First() { A a; a.a = 1; ReportHit(3.0, 0, a); }
[shader("intersection")] void Second() { B b; b.b = 1; ReportHit(3.0, 0, b); }
"""
    code = crosstl.translate(_file(tmp_path, source), "vulkan")
    _accepted("spirv", code, "intersection")
    both = source + (
        '[shader("intersection")] void Both() {'
        " A a; a.a = 1; ReportHit(3.0, 0, a); B b; b.b = 1; ReportHit(4.0, 0, b); }"
    )
    with pytest.raises(ValueError, match="several struct types"):
        crosstl.translate(_file(tmp_path, both), "vulkan")
