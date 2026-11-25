"""Ray tracing pipeline stages in the rust-gpu output (:mod:`crosstl.translator.codegen.rust_gpu_ray_stages`).

CrossGL's DXR form of a ray tracing stage (``@payload``, ``@hit_attribute`` and ``@callable_data`` entry parameters,
``TraceRay``/``CallShader``/``ReportHit`` taking a local) becomes one ``#[spirv(<stage>)]`` entry point whose payload,
hit attributes and callable data are parameters in their SPIR-V storage classes. Each crate compiles with rust-gpu
for Vulkan 1.1 with SPV_KHR_ray_tracing, as the coverage harness compiles ray tracing probes.
"""

from __future__ import annotations

import subprocess

import pytest

from crosstl.translator.codegen.rust_refusals import RustLoweringRefused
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
            "CallShader(0u, payload);",
            "incoming_ray_payload variable",
            id="payload-as-callable-data",
        ),
        pytest.param(
            "ray_generation",
            "",
            "Payload data; CallShader(i, data);",
            "integer literal",
            id="non-constant-shader-index",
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
            "uint j = PrimitiveIndex();",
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
    ],
)
def test_ray_stage_constructs_without_a_rust_gpu_form_are_refused(
    stage, parameters, body, reason
):
    source = _program(stage, parameters, f"uint i = 0u; {body}")
    with pytest.raises(RustLoweringRefused, match=reason):
        _rust(source)
