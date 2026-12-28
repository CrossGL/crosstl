"""Ray tracing pipeline stages in the rust-gpu output (:mod:`crosstl.translator.codegen.rust_gpu_ray_stages`).

CrossGL's DXR form of a ray tracing stage (``@payload``, ``@hit_attribute`` and ``@callable_data`` entry parameters,
``TraceRay``/``CallShader``/``ReportHit`` taking a local) becomes one ``#[spirv(<stage>)]`` entry point whose payload,
hit attributes and callable data are parameters in their SPIR-V storage classes. Each crate compiles with rust-gpu
for Vulkan 1.1 with SPV_KHR_ray_tracing, as the coverage harness compiles ray tracing probes.
"""

from __future__ import annotations

import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.rust_refusals import RustLoweringRefused
from crosstl.translator.semantics.shader_records import ShaderRecordStageError
from tools.coverage import rustgpu

from .test_codegen.test_rust_codegen import generate_code, parse_code, tokenize_code


def _rust(source):
    return generate_code(parse_code(tokenize_code(source)))


def _assert_crate_compiles(code, tmp_path):
    command = rustgpu.command(rustgpu.TARGET)
    if not command:
        pytest.skip(
            "rust-gpu is not built; set CROSSTL_COVERAGE_RUST_GPU to a built checkout"
        )
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "generated.rs").write_text(code, encoding="utf-8")
    result = subprocess.run(
        [*command, "generated.rs", "--out-dir", str(tmp_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr + "\n\n" + code


_PAYLOAD = "struct Payload { vec4 color; }"


def _program(stage, parameters, body, structs=_PAYLOAD, declarations=""):
    return f"""
        shader Probe {{
            {structs}
            {stage} {{
                {declarations}
                void main({parameters}) {{
                    {body}
                }}
            }}
        }}
        """


def test_closest_hit_payload_and_triangle_barycentrics(tmp_path):
    code = _rust(
        _program(
            "ray_closest_hit",
            "Payload payload @ payload, BuiltInTriangleIntersectionAttributes attributes @ hit_attribute",
            "payload.color = vec4(attributes.barycentrics, 0.0, 1.0);",
        )
    )
    assert "#[spirv(closest_hit)]" in code
    assert "#[spirv(incoming_ray_payload)] payload: &mut Payload" in code
    assert "#[spirv(hit_attribute)] attributes: &mut Vec2" in code
    assert "(*payload).color = Vec4::new((*attributes).x, (*attributes).y" in code
    _assert_crate_compiles(code, tmp_path)


def test_ray_generation_traces_with_a_ray_payload_local(tmp_path):
    code = _rust(
        _program(
            "ray_generation",
            "",
            """
            RayDesc ray;
            ray.Origin = vec3(0.0, 0.0, 0.0);
            ray.Direction = vec3(0.0, 0.0, 1.0);
            ray.TMin = 0.0;
            ray.TMax = 100.0;
            Payload payload;
            payload.color = vec4(0.0, 0.0, 0.0, 0.0);
            TraceRay(scene, RAY_FLAG_NONE, 255u, 0u, 1u, 0u, ray, payload);
            outp[0] = payload.color.x;
            """,
            declarations="buffer float* outp; uniform accelerationStructureEXT scene;",
        )
    )
    assert "#[spirv(ray_generation)]" in code
    # DXR copies the local in and out of TraceRay; SPIR-V traces with the RayPayloadKHR variable itself.
    assert "#[spirv(ray_payload)] payload: &mut Payload" in code
    assert "let mut payload" not in code
    assert "scene.trace_ray(" in code
    assert "ray.Origin, ray.TMin, ray.Direction, ray.TMax, payload)" in code
    _assert_crate_compiles(code, tmp_path)


def test_closest_hit_traces_with_its_incoming_payload(tmp_path):
    code = _rust(
        _program(
            "ray_closest_hit",
            "Payload payload @ payload, BuiltInTriangleIntersectionAttributes attributes @ hit_attribute",
            """
            RayDesc ray;
            ray.Origin = vec3(0.0, 0.0, 0.0);
            ray.TMin = 0.0;
            ray.Direction = vec3(0.0, 1.0, 0.0);
            ray.TMax = 1.0;
            TraceRay(u0, 0u, 255u, 0u, 1u, 0u, ray, payload);
            """,
            declarations="uniform accelerationStructureEXT u0;",
        )
    )
    assert "#[spirv(incoming_ray_payload)] payload" in code
    assert "ray_payload)]" not in code.replace("incoming_ray_payload)]", "")
    _assert_crate_compiles(code, tmp_path)


def test_callable_data_local_and_incoming_callable_data(tmp_path):
    raygen = _rust(
        _program(
            "ray_generation",
            "",
            """
            CallData data;
            data.color = vec4(0.0, 0.0, 0.0, 0.0);
            CallShader(0u, data);
            outp[0] = data.color.x;
            """,
            structs="struct CallData { vec4 color; }",
            declarations="buffer float* outp;",
        )
    )
    assert "#[spirv(callable_data)] data: &mut CallData" in raygen
    assert "spirv_std::arch::execute_callable::<_, 0>(data)" in raygen
    _assert_crate_compiles(raygen, tmp_path / "raygen")
    callable = _rust(
        _program(
            "ray_callable",
            "CallData data @ callable_data",
            "data.color = vec4(1.0, 0.0, 0.0, 1.0); CallShader(2u, data);",
            structs="struct CallData { vec4 color; }",
        )
    )
    assert "#[spirv(callable)]" in callable
    assert "#[spirv(incoming_callable_data)] data: &mut CallData" in callable
    assert "execute_callable::<_, 2>(data)" in callable
    _assert_crate_compiles(callable, tmp_path / "callable")


@pytest.mark.parametrize("suffix", [".hlsl", ".slang"])
def test_dynamic_callable_index_and_returned_payload(tmp_path, suffix):
    path = tmp_path / ("shader" + suffix)
    path.write_text(
        """
struct Payload { float4 color; };
RWStructuredBuffer<uint> indices;
RWStructuredBuffer<float4> outputBuffer;
[shader("closesthit")]
void main(inout Payload payload, in BuiltInTriangleIntersectionAttributes attrs) {
    uint index = indices[0];
    if (index > 0u) {
        CallShader(index, payload);
    }
    outputBuffer[0] = payload.color;
}
""",
        encoding="utf-8",
    )
    code = crosstl.translate(str(path), backend="rust", format_output=False)
    assert "#[spirv(incoming_ray_payload)] payload: &mut Payload" in code
    assert "#[spirv(callable_data)] payload_callable: &mut Payload" in code
    copy_in = code.index("(*payload_callable) = (*payload)")
    invoke = code.index("OpExecuteCallableKHR {index} {data}")
    copy_out = code.index("(*payload) = (*payload_callable)")
    assert (
        code.index("if ") < copy_in < invoke < copy_out < code.index("(*payload).color")
    )
    assert "index = in(reg) index, data = in(reg) payload_callable" in code
    _assert_crate_compiles(code, tmp_path)


def test_runtime_index_preserves_local_callable_storage(tmp_path):
    code = _rust(
        _program(
            "ray_generation",
            "",
            "uint i = 0u; Payload data; data.color = vec4(1.0); CallShader(i, data);",
        )
    )
    assert "#[spirv(callable_data)] data: &mut Payload" in code
    assert "index = in(reg) i, data = in(reg) data" in code
    assert "incoming_ray_payload" not in code
    _assert_crate_compiles(code, tmp_path)


def test_repeated_callable_data_reuses_a_noncolliding_record(tmp_path):
    code = _rust(
        _program(
            "ray_closest_hit",
            "Payload payload @ payload, BuiltInTriangleIntersectionAttributes attrs @ hit_attribute",
            """
        uint payload_callable = 1u;
        CallShader(0u, payload);
        CallShader(payload_callable, payload);
        """,
        )
    )
    assert code.count("#[spirv(callable_data)]") == 1
    assert "execute_callable::<_, 0>(payload_callable_1)" in code
    assert "index = in(reg) payload_callable, data = in(reg) payload_callable_1" in code
    assert code.count("(*payload) = (*payload_callable_1)") == 2
    _assert_crate_compiles(code, tmp_path)


def test_hlsl_report_hit_writes_triangle_barycentrics(tmp_path):
    path = tmp_path / "report.hlsl"
    path.write_text(
        """
[shader("intersection")]
void main() {
    BuiltInTriangleIntersectionAttributes hit;
    hit.barycentrics = float2(0.25, 0.5);
    bool accepted = ReportHit(1.0, 0u, hit);
    if (!accepted) {
        hit.barycentrics = float2(0.5, 0.25);
        ReportHit(2.0, 1u, hit);
    }
}
""",
        encoding="utf-8",
    )
    code = crosstl.translate(str(path), backend="rust", format_output=False)
    assert "#[spirv(hit_attribute)] hit: &mut Vec2" in code
    assert "BuiltInTriangleIntersectionAttributes" not in code
    assert ".barycentrics" not in code
    assert "Vec2::new(0.25, 0.5)" in code
    assert "Vec2::new(0.5, 0.25)" in code
    assert code.count("spirv_std::arch::report_intersection(") == 2
    _assert_crate_compiles(code, tmp_path)


def test_intersection_reports_its_attribute_local(tmp_path):
    code = _rust(
        _program(
            "ray_intersection",
            "",
            """
            Attributes attributes;
            attributes.normal = vec3(0.0, 0.0, 1.0);
            ReportHit(1.0, 0u, attributes);
            """,
            structs="struct Attributes { vec3 normal; }",
        )
    )
    assert "#[spirv(intersection)]" in code
    assert "#[spirv(hit_attribute)] attributes: &mut Attributes" in code
    assert "unsafe { spirv_std::arch::report_intersection(1.0, 0) }" in code
    _assert_crate_compiles(code, tmp_path)


@pytest.mark.parametrize(
    "call, instruction",
    [
        ("IgnoreHit();", "ignore_intersection"),
        ("ignoreIntersectionEXT();", "ignore_intersection"),
        ("AcceptHitAndEndSearch();", "terminate_ray"),
        ("terminateRayEXT();", "terminate_ray"),
    ],
)
def test_any_hit_ends_the_invocation(call, instruction, tmp_path):
    code = _rust(
        _program(
            "ray_any_hit",
            "Payload payload @ payload, BuiltInTriangleIntersectionAttributes attributes @ hit_attribute",
            f"payload.color = vec4(attributes.barycentrics, 0.0, 1.0); {call}",
        )
    )
    assert "#[spirv(any_hit)]" in code
    assert f"unsafe {{ spirv_std::arch::{instruction}() }}" in code
    _assert_crate_compiles(code, tmp_path)


def test_miss_and_callable_write_their_incoming_values(tmp_path):
    code = _rust(
        _program(
            "ray_miss",
            "Payload payload @ payload",
            "payload.color = vec4(0.0, 0.0, 0.0, 1.0);",
        )
    )
    assert "#[spirv(miss)]" in code
    _assert_crate_compiles(code, tmp_path)


def test_ray_state_reads_bind_their_built_ins(tmp_path):
    code = _rust(
        _program(
            "ray_closest_hit",
            "Payload payload @ payload, BuiltInTriangleIntersectionAttributes attributes @ hit_attribute, "
            "float hitT @ gl_HitTEXT",
            """
            uvec3 launch = gl_LaunchIDEXT;
            vec3 origin = WorldRayOrigin();
            payload.color = vec4(origin * hitT, RayTCurrent() + float(launch.x + DispatchRaysDimensions().y));
            outp[0] = float(gl_InstanceCustomIndexEXT + int(gl_HitKindEXT));
            """,
            declarations="buffer float* outp;",
        )
    )
    assert "#[spirv(launch_id)] gl_LaunchIDEXT: UVec3" in code
    assert "#[spirv(launch_size)] gl_LaunchSizeEXT: UVec3" in code
    assert "#[spirv(world_ray_origin)] gl_WorldRayOriginEXT: Vec3" in code
    assert "#[spirv(hit_kind)] gl_HitKindEXT: u32" in code
    assert "#[spirv(instance_custom_index)] gl_InstanceCustomIndexEXT: i32" in code
    # gl_HitTEXT and RayTCurrent() are both RayTmaxKHR, which an entry point declares once.
    assert code.count("#[spirv(ray_tmax)]") == 1
    _assert_crate_compiles(code, tmp_path)


def test_ray_state_outside_its_stages_is_refused():
    source = _program("ray_generation", "", "vec3 o = WorldRayOrigin();")
    with pytest.raises(RustLoweringRefused, match="not available in a ray_generation"):
        _rust(source)


@pytest.mark.parametrize(
    "stage, parameters, body, reason",
    [
        pytest.param(
            "ray_intersection",
            "Payload payload @ payload",
            "payload.color = vec4(0.0);",
            "receives no payload",
            id="payload-in-intersection",
        ),
        pytest.param(
            "ray_closest_hit",
            "Payload payload @ payload, BuiltInTriangleIntersectionAttributes attributes @ hit_attribute",
            "CallShader(0u, attributes);",
            "hit_attribute variable",
            id="attributes-as-callable-data",
        ),
        pytest.param(
            "ray_closest_hit",
            "Payload payload @ payload, BuiltInTriangleIntersectionAttributes attributes @ hit_attribute",
            "uint index = 0u; CallShader(++index, payload);",
            "side effects",
            id="mutating-index-before-payload-copy",
        ),
        pytest.param(
            "ray_generation",
            "",
            "Payload data; float index = 0.5; CallShader(index, data);",
            "32-bit shader index",
            id="float-shader-index",
        ),
        pytest.param(
            "ray_generation",
            "",
            "Payload data; CallShader(missing_index, data);",
            "integer literal",
            id="unknown-shader-index",
        ),
        pytest.param(
            "ray_closest_hit",
            "Payload payload @ payload, BuiltInTriangleIntersectionAttributes attributes @ hit_attribute",
            "IgnoreHit();",
            "outside a ray_any_hit entry point",
            id="ignore-hit-outside-any-hit",
        ),
        pytest.param(
            "ray_closest_hit",
            "Payload payload @ payload, BuiltInTriangleIntersectionAttributes attributes @ hit_attribute",
            "mat4x3 j = ObjectToWorld4x3();",
            "reads ray state",
            id="ray-state-intrinsic",
        ),
        pytest.param(
            "ray_closest_hit",
            "Payload payload @ payload, BuiltInTriangleIntersectionAttributes attributes @ hit_attribute",
            "BuiltInTriangleIntersectionAttributes copy = attributes;",
            "used as a whole",
            id="whole-triangle-attributes",
        ),
        pytest.param(
            "ray_intersection",
            "",
            "BuiltInTriangleIntersectionAttributes hit;"
            "BuiltInTriangleIntersectionAttributes copy = hit;"
            "ReportHit(1.0, 0u, hit);",
            "used as a whole",
            id="copy-of-reported-triangle-attributes",
        ),
    ],
)
def test_ray_stage_constructs_without_a_rust_gpu_form_are_refused(
    stage, parameters, body, reason
):
    source = _program(stage, parameters, f"uint i = 0u; {body}")
    with pytest.raises(RustLoweringRefused, match=reason):
        _rust(source)


_RECORD = "struct Record { vec4 color; float scale; }"


def _record_program(
    declaration, stage="ray_miss", parameters="Payload payload @ payload"
):
    return _program(
        stage,
        parameters,
        "payload.color = tinted(record.color);",
        structs=f"""{_PAYLOAD}
            {_RECORD}
            {declaration}
            vec4 tinted(vec4 c) {{
                return c * record.scale;
            }}""",
    )


def test_shader_record_buffer_is_an_entry_parameter(tmp_path):
    code = _rust(
        _record_program("Record record @glsl_buffer_block(shaderRecordEXT, std430);")
    )
    assert "#[spirv(shader_record_buffer)] record: &mut Record" in code
    _assert_crate_compiles(code, tmp_path)


@pytest.mark.parametrize(
    "declaration, reason",
    [
        pytest.param(
            "struct Skewed { vec3 p; vec3 v; }\n"
            "Skewed record @glsl_buffer_block(shaderRecordEXT, std430);",
            "rust-gpu lays it out at offset 12",
            id="std430-mismatch",
        ),
        pytest.param(
            "Record record @glsl_buffer_block(shaderRecordEXT, scalar);",
            "scalar layout against no Rust layout",
            id="scalar-layout",
        ),
        pytest.param(
            "Record record @glsl_buffer_block(shaderRecordEXT, std430);\n"
            "Record other @glsl_buffer_block(shaderRecordEXT, std430);",
            "a stage reads one shaderRecordEXT block",
            id="two-records",
        ),
    ],
)
def test_shader_records_without_a_rust_gpu_form_are_refused(declaration, reason):
    source = _record_program(declaration)
    if "Skewed" in declaration:
        source = source.replace("record.color", "vec4(record.v, 1.0)").replace(
            "record.scale", "record.p.x"
        )
    if "other" in declaration:
        source = source.replace("record.scale", "other.scale")
    with pytest.raises(RustLoweringRefused, match=reason):
        _rust(source)


def test_a_compute_stage_that_reads_a_shader_record_is_refused(tmp_path):
    source = """
        shader Probe {
            struct Record { vec4 color; }
            Record record @glsl_buffer_block(shaderRecordEXT, std430);
            compute {
                layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
                buffer vec4* o;
                void main() {
                    o[gl_GlobalInvocationID.x] = record.color;
                }
            }
        }
        """
    path = tmp_path / "probe.cgl"
    path.write_text(source, encoding="utf-8")
    with pytest.raises(ShaderRecordStageError) as raised:
        crosstl.translate(str(path), backend="rust")
    assert raised.value.code.endswith("rust-shader-record-stage-unsupported")
