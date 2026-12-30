"""Ray tracing pipelines in Metal output: the functions, structures and refusals of each stage.

See :mod:`crosstl.translator.codegen.metal_ray_pipeline`. ``test_metal_ray_pipeline_values.py`` runs such a pipeline.
"""

from __future__ import annotations

import re

import pytest

import crosstl
from crosstl.translator.codegen.metal_refusals import MetalLoweringRefused
from crosstl.translator.semantics import MetalRayDispatchUnsupportedError
from tests.conformance.corpus import checks

PAYLOAD = "struct Payload { float3 color; float distance; };\n"
TRIANGLE = "in BuiltInTriangleIntersectionAttributes a"
RESOURCES = """StructuredBuffer<float4> colors : register(t1);
Texture2D<float4> albedo : register(t2);
SamplerState linear_sampler : register(s0);
cbuffer Light : register(b0) { float4 position; float4 tint; };
"""


def translate(tmp_path, source, name="shader.hlsl"):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend="metal", format_output=False)
    artifact = tmp_path / "out.metal"
    artifact.write_text(code, encoding="utf-8")
    verdict = checks.check(artifact, "metal", ["compute"])
    assert verdict["verdict"] in {"accepted", "unavailable"}, verdict.get("log", "")
    return code


def refusal(tmp_path, source, name="shader.hlsl", error=MetalLoweringRefused):
    with pytest.raises(error) as caught:
        translate(tmp_path, source, name)
    return str(caught.value)


def structure(code, name):
    """The members of the structure ``name``, one string each."""
    body = re.search(rf"struct {name} \{{(.*?)\n\}};", code, re.S)[1]
    return [" ".join(member.split()) for member in body.split(";") if member.strip()]


def test_a_hit_shader_reads_its_resources_from_the_record(tmp_path):
    code = translate(
        tmp_path,
        PAYLOAD
        + RESOURCES
        + f"""float3 sampled(float2 uv) {{ return albedo.SampleLevel(linear_sampler, uv, 0).xyz; }}
[shader("closesthit")]
void main(inout Payload p, {TRIANGLE}) {{
    p.color = sampled(a.barycentrics) * colors[PrimitiveIndex()].xyz * tint.xyz;
}}
""",
    )
    assert structure(code, "CrossGLRayResources") == [
        "constant Light* light",
        "texture2d<float> albedo",
        "const device float4* colors",
        "sampler linear_sampler",
    ]
    assert "*static_cast<constant CrossGLRayResources*>(crossgl_record.resources);" in (
        code
    )
    assert "constant Light& light = *crossgl_resources.light;" in code
    assert "sampled(a.barycentrics, albedo, linear_sampler)" in code
    assert "[[buffer(" not in code and "[[texture(" not in code


def test_stages_of_one_program_share_the_resource_structure(tmp_path):
    code = translate(
        tmp_path,
        PAYLOAD + RESOURCES + f"""[shader("closesthit")]
void hit(inout Payload p, {TRIANGLE}) {{ p.color = colors[0].xyz; }}
[shader("miss")]
void sky(inout Payload p) {{ p.color = tint.xyz; }}
[shader("miss")]
void nothing(inout Payload p) {{ p.distance = -1; }}
""",
    )
    assert code.count("struct CrossGLRayResources {") == 1
    assert "_Resources {" not in code
    hit, sky, nothing = (
        re.search(rf"void {name}\(.*?\n\}}\n", code, re.S)[0]
        for name in ("closesthit_main", "miss_main", "miss_main_2")
    )
    # Each names the members that it reads.
    assert "crossgl_resources.colors" in hit and "resources.light" not in hit
    assert "crossgl_resources.light" in sky and "resources.colors" not in sky
    assert "crossgl_resources" not in nothing


def test_buffer_arrays_are_members_and_unbounded_textures_a_pointer(tmp_path):
    code = translate(
        tmp_path,
        PAYLOAD + f"""StructuredBuffer<float4> meshes[2] : register(t0, space1);
Texture2D<float4> textures[] : register(t0, space2);
SamplerState s : register(s0);
[shader("closesthit")]
void main(inout Payload p, {TRIANGLE}) {{
    p.color = meshes[InstanceID() & 1][PrimitiveIndex()].xyz
        + textures[NonUniformResourceIndex(InstanceID())].SampleLevel(s, a.barycentrics, 0).xyz;
}}
""",
    )
    members = structure(code, "CrossGLRayResources")
    assert "const device float4* meshes_0" in members
    assert "const device float4* meshes_1" in members
    rebuilt = code.index("array<const device float4*, 2> meshes = {meshes_0, meshes_1}")
    assert code.index("meshes_1 = crossgl_resources.meshes_1;") < rebuilt


RECORDS = {
    "shader.hlsl": PAYLOAD + """struct Record { float4 tint; float weights[3]; };
[[vk::shader_record_ext]] ConstantBuffer<Record> record;
[shader("miss")]
void main(inout Payload p) { p.color = record.tint.xyz * record.weights[2]; }
""",
    "shader.rmiss": (
        """#version 460
#extension GL_EXT_ray_tracing : require
layout(location = 0) rayPayloadInEXT vec4 color;
layout(shaderRecordEXT, std430) readonly buffer Record { vec4 tint; float weights[3]; } record;
void main() { color = record.tint * record.weights[2]; }
"""
    ),
}


@pytest.mark.parametrize("name", RECORDS)
def test_a_shader_record_is_read_through_its_pointer(tmp_path, name):
    code = translate(tmp_path, RECORDS[name], name)
    assert re.search(
        r"const device (\w+)\*? ?\*? ?record = ?static_cast<const device \1 ?\*>"
        r"\(crossgl_record\.data\);",
        code,
    ), code
    assert "CrossGLRayResources" not in code


def test_an_any_hit_shader_decides_about_the_candidate(tmp_path):
    code = translate(
        tmp_path,
        PAYLOAD + f"""[shader("anyhit")]
void main(inout Payload p, {TRIANGLE}) {{
    p.distance += 1;
    if (a.barycentrics.x > 0.5) IgnoreHit();
    if (a.barycentrics.y > 0.5) {{ AcceptHitAndEndSearch(); }}
    p.color = float3(HitKind(), 0, 0);
}}
""",
    )
    body = re.search(r"uint main_decision\(.*?\n\}\n", code, re.S)[0]
    assert re.findall(r"return (\d)u;", body) == ["0", "2", "1"]
    assert "crossgl_incoming.hit_kind = crossgl_front_facing ? 254u : 255u;" in code
    # What the shader wrote before it ignored the hit stays in the payload.
    write = code.index("crossgl_write_payload(crossgl_carried, p);")
    assert write < code.index("crossgl_hit.accept = crossgl_decision != 0u;")


INTERSECTIONS = {
    "shader.hlsl": (
        """struct Attributes { float3 normal; };
bool report(float t) { Attributes a; a.normal = float3(0, 0, 1); return ReportHit(t, 2, a); }
[shader("intersection")]
void main() { if (!report(RayTMin() + 1)) { report(RayTCurrent()); } }
"""
    ),
    "shader.rint": (
        """#version 460
#extension GL_EXT_ray_tracing : require
struct Attributes { vec3 normal; };
hitAttributeEXT Attributes a;
bool report(float t) { a.normal = vec3(0.0, 0.0, 1.0); return reportIntersectionEXT(t, 2u); }
void main() { if (!report(gl_RayTminEXT + 1.0)) { report(gl_RayTmaxEXT); } }
"""
    ),
    "shader.cgl": (
        """shader Probe {
    struct Attributes { vec3 normal; };
    ray_intersection {
        void main(float lo @min_distance, float hi @max_distance, uint id @primitive_id) {
            if (!ReportHit(lo + float(id), 2u, Attributes(vec3(0.0, 0.0, 1.0)))) {
                ReportHit(hi, 2u, Attributes(vec3(0.0)));
            }
        }
    }
}
"""
    ),
}


@pytest.mark.parametrize("name", INTERSECTIONS)
def test_an_intersection_shader_returns_the_closest_hit_it_reports(tmp_path, name):
    code = translate(tmp_path, INTERSECTIONS[name], name)
    assert (
        "[[intersection(bounding_box, triangle_data, instancing, world_space_data)]] "
        "CrossGLReportedHit intersection_main(float crossgl_max_distance [[max_distance]], "
    ) in code
    assert "crossgl_report_hit(crossgl_ray, " in code
    assert "return crossgl_reported_hit(crossgl_carried, crossgl_ray);" in code
    if name == "shader.cgl":
        assert "main_report(lo, hi, id, crossgl_ray);" in code
    assert "ReportHit(" not in code


_OUTPUT_BUFFER = """#version 460
#extension GL_EXT_ray_tracing : require
layout(std430, binding = 0) buffer Output {
    float outp[];
};
void main() {
    outp[0] = 1.0;
}
"""


@pytest.mark.parametrize("nested", [False, True])
def test_intersection_output_block_is_not_a_stage_result(tmp_path, nested):
    source = _OUTPUT_BUFFER
    if nested:
        source = source.replace("void main()", "void writeSlot()") + """
void relay() { writeSlot(); }
void main() { relay(); }
"""
    direct = translate(tmp_path, source, "probe.rint")
    saved = crosstl.translate(
        str(tmp_path / "probe.rint"), backend="cgl", format_output=False
    )
    assert "output.outp" in saved
    replay = translate(tmp_path, saved, "probe.cgl")
    for code in (direct, replay):
        assert structure(code, "CrossGLRayResources") == ["device uchar* output"]
        assert "device uchar* output = crossgl_resources.output;" in code
        assert "thread CrossGLReportedHit& output" not in code
        assert "(*reinterpret_cast<device float*>(output + 0)) = 1.0;" in code
        helpers = ("main_report", "relay", "writeSlot") if nested else ("main_report",)
        for name in helpers:
            assert f"void {name}(device uchar* output)" in code
            assert f"{name}(output);" in code
        assert "return crossgl_reported_hit(crossgl_carried, crossgl_ray);" in code


def test_intersection_storage_named_output_keeps_its_declared_type(tmp_path):
    code = translate(
        tmp_path,
        """shader Scene {
    RWStructuredBuffer<float> output @binding(1);
    ray_intersection { void main() { output[0] = 1.0; } }
}
""",
        "scene.cgl",
    )
    assert "void main_report(device float* output)" in code
    assert "output[0] = 1.0;" in code
    assert "main_report(output);" in code


def test_helpers_without_the_resource_still_capture_the_stage_output(tmp_path):
    code = translate(
        tmp_path,
        """shader Screen {
    struct VertexOutput { vec4 position @gl_Position; }
    vertex {
        void place() { output.position = vec4(1.0, 2.0, 3.0, 4.0); }
        void relay() { place(); }
        VertexOutput main() {
            VertexOutput output;
            relay();
            return output;
        }
    }
}
""",
        "screen.cgl",
    )
    for name in ("place", "relay"):
        assert f"void {name}(thread VertexOutput& output)" in code
        assert f"{name}(output);" in code
    assert "output.position = float4(1.0, 2.0, 3.0, 4.0);" in code


def test_a_callable_shader_and_its_caller(tmp_path):
    code = translate(
        tmp_path,
        """struct Data { float4 value; };
RWStructuredBuffer<float4> result : register(u0);
[shader("raygeneration")]
void start() { Data d = { float4(1, 2, 3, 4) }; CallShader(3, d); result[DispatchRaysIndex().x] = d.value; }
[shader("callable")]
void main(inout Data d) { d.value *= DispatchRaysDimensions().x; Data more = d; CallShader(1, more); }
""",
    )
    assert "crossgl_call_shader(crossgl_ray, 3, d);" in code
    assert "crossgl_call_shader(crossgl_ray, 1, more);" in code
    assert "thread Data& d = *static_cast<thread Data*>(crossgl_data);" in code
    # Nothing traces a ray here.
    assert "crossgl_trace_ray" not in code


def test_a_ray_generation_shader_without_a_trace_needs_no_pipeline(tmp_path):
    code = translate(
        tmp_path,
        PAYLOAD + """RWStructuredBuffer<uint> result : register(u0);
uint column() { return DispatchRaysIndex().x; }
[shader("raygeneration")]
void start() { result[column()] = DispatchRaysDimensions().x; }
[shader("miss")]
void main(inout Payload p) { p.distance = 0; }
""",
    )
    kernel = re.search(r"kernel void .*?\n\}\n", code, re.S)[0]
    assert "crossgl_ray_pipeline" not in kernel
    assert "crossgl_ray.launch_id = thread_position_in_grid;" in kernel
    assert "result[column(crossgl_ray)] = crossgl_ray.launch_size.x;" in kernel


RAYGEN = PAYLOAD + """RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float4> result : register(u0);
cbuffer Options : register(b0) { uint options; };
[shader("raygeneration")]
void main() {
    RayDesc r = { float3(0, 0, 0), 0.0, float3(0, 0, 1), 100.0 };
    Payload p = { float3(0, 0, 0), 0 };
    TraceRay(scene, FLAGS, 0xff, 0, 1, 0, r, p);
    result[0] = float4(p.color, p.distance);
}
"""


def test_ray_flags_select_the_intersectors_settings(tmp_path):
    code = translate(tmp_path, RAYGEN.replace("FLAGS", "options"))
    trace = re.search(r"void crossgl_trace_ray\(.*?\n\}\n", code, re.S)[0]
    settings = re.findall(r"tracer\.(\w+)\(", trace)
    assert settings == [
        "force_opacity",
        "set_opacity_cull_mode",
        "set_triangle_cull_mode",
        "set_geometry_cull_mode",
        "accept_any_intersection",
        "intersect",
        "intersect",
    ]
    assert "crossgl_trace_ray(crossgl_ray, scene, options, 255, 0, 1, 0, r, p);" in (
        re.sub(r"\boptions\.options\b", "options", code)
    )


@pytest.mark.parametrize(
    ("flags", "reason"),
    [
        ("RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_CULL_OPAQUE", "more than one of"),
        ("0x800", "bits outside"),
    ],
)
def test_undefined_constant_flags_are_refused(tmp_path, flags, reason):
    message = refusal(tmp_path, RAYGEN.replace("FLAGS", flags))
    assert "TraceRay flags" in message and reason in message


def closest_hit(body):
    return (
        PAYLOAD
        + f'[shader("closesthit")]\nvoid main(inout Payload p, {TRIANGLE}) {{ {body} }}\n'
    )


@pytest.mark.parametrize(
    ("source", "reason"),
    [
        (
            closest_hit("IgnoreHit();"),
            "IgnoreHit is not a function of a ray_closest_hit shader",
        ),
        (
            closest_hit("ReportHit(1.0, 0, a);"),
            "ReportHit is not a function of a ray_closest_hit shader",
        ),
        (
            PAYLOAD
            + "void drop(float x) { if (x > 0.5) IgnoreHit(); }\n"
            + f'[shader("anyhit")]\nvoid main(inout Payload p, {TRIANGLE}) {{ drop(a.barycentrics.x); }}\n',
            "IgnoreHit ends an any-hit shader from inside another function",
        ),
        (
            PAYLOAD
            + "struct Sphere { float3 normal; };\n"
            + '[shader("intersection")]\nvoid test() { Sphere s; s.normal = float3(0, 0, 1); ReportHit(1.0, 0, s); }\n'
            + '[shader("anyhit")]\nvoid main(inout Payload p, in Sphere s) { p.color = s.normal; }\n',
            "Metal calls one function for a candidate, not both",
        ),
    ],
)
def test_what_metal_cannot_express_is_refused(tmp_path, source, reason):
    assert reason in refusal(tmp_path, source)


def test_vertex_positions_of_the_hit_triangle_are_refused(tmp_path):
    source = """#version 460
#extension GL_EXT_ray_tracing : require
#extension GL_EXT_ray_tracing_position_fetch : require
layout(location = 0) rayPayloadInEXT vec3 color;
void main() { color = gl_HitTriangleVertexPositionsEXT[0]; }
"""
    message = refusal(
        tmp_path, source, "shader.rchit", MetalRayDispatchUnsupportedError
    )
    assert "gl_HitTriangleVertexPositionsEXT" in message and "target metal" in message


def test_a_program_with_its_own_function_table_traces_itself(tmp_path):
    code = translate(
        tmp_path,
        """shader Probe {
    accelerationStructureEXT scene @binding(0);
    intersection_function_table<triangle_data, instancing> functions @binding(1);
    ray_generation {
        void main() {
            TraceRay(scene, 0, 0xff, 0, 1, 0, vec3(0.0), 0.001, vec3(0.0, 0.0, 1.0), 1000.0, 0);
        }
    }
}
""",
        "shader.cgl",
    )
    assert "CrossGLRayPipeline" not in code
    assert ".intersect(" in code


def test_the_input_program_is_not_modified():
    from crosstl.translator import parse
    from crosstl.translator.codegen.metal_codegen import MetalCodeGen

    program = parse(INTERSECTIONS["shader.cgl"])
    first = MetalCodeGen().generate(program)
    assert all(not s.name.startswith("CrossGL") for s in program.structs)
    assert MetalCodeGen().generate(program) == first


@pytest.mark.parametrize(
    "value", ["made()", "many[1]", "held.sphere", "shared_sphere", "(Sphere)0"]
)
def test_the_structure_of_a_reported_hit_is_found(tmp_path, value):
    source = (
        PAYLOAD
        + "struct Sphere { float3 normal; };\nstruct Held { Sphere sphere; };\n"
        + "static Sphere shared_sphere;\n"
        + "Sphere made() { Sphere s; s.normal = float3(0, 0, 1); return s; }\n"
        + '[shader("intersection")]\nvoid test() {\n'
        + "    Sphere many[2]; many[0] = made(); many[1] = made();\n"
        + "    Held held; held.sphere = made(); shared_sphere = made();\n"
        + f"    ReportHit(1.0, 0, {value});\n}}\n"
        + '[shader("anyhit")]\nvoid main(inout Payload p, in Sphere s) { p.color = s.normal; }\n'
    )
    assert "hits that an intersection shader reports ('Sphere')" in refusal(
        tmp_path, source
    )
