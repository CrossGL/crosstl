"""Hit objects of shader execution reordering in every language that has them: HLSL, GLSL, SPIR-V and Slang."""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.semantics.hit_objects import HitObjectUnsupportedError

HLSL = """
RaytracingAccelerationStructure scene : register(t0);
RWTexture2D<float4> image : register(u0);
struct [raypayload] P { float4 color : read(caller) : write(caller, closesthit, miss); };
struct At { float2 b; };
dx::HitObject trace(RayDesc r, inout P p) {
  return dx::HitObject::TraceRay(scene, RAY_FLAG_NONE, 0xff, 0, 1, 0, r, p);
}
dx::HitObject pick(bool b, RayDesc r) {
  dx::HitObject k = dx::HitObject::MakeNop();
  if (b) { k = dx::HitObject::MakeMiss(0, 1, r); return k; }
  return k;
}
float dist(dx::HitObject h) { return h.IsHit() ? h.GetRayTCurrent() : -1.0; }
[shader("raygeneration")] void main() {
  RayDesc r;
  r.Origin = float3(DispatchRaysIndex().xy, 0); r.TMin = 0.01; r.Direction = float3(0, 0, 1); r.TMax = 100;
  P p; p.color = 0;
  dx::HitObject h = dx::HitObject::TraceRay(scene, RAY_FLAG_NONE, 0xff, 0, 1, 0, r, p);
  dx::HitObject n = trace(r, p);
  if (h.IsHit()) {
    At a; h.GetAttributes(a);
    p.color.xy = a.b;
    p.color.z = h.GetInstanceID() + h.GetHitKind();
    p.color.w = h.GetObjectToWorld3x4()[1][3];
  }
  n = pick(p.color.x > 1, r);
  dx::MaybeReorderThread(h);
  dx::MaybeReorderThread(n, 1, 2);
  dx::HitObject::Invoke(h, p);
  image[DispatchRaysIndex().xy] = p.color + dist(h);
}
"""
SLANG = """
RaytracingAccelerationStructure scene; RWTexture2D<float4> image;
struct P { float4 c; };
struct At { float2 b; };
[shader("raygeneration")] void main() {
  RayDesc r; r.Origin = float3(0); r.Direction = float3(0, 0, 1); r.TMin = 0.1; r.TMax = 100;
  P p; p.c = 0;
  HitObject h = HitObject::MakeMiss(1, r);
  h = HitObject::TraceRay(scene, 0, 0xff, 0, 1, 0, r, p);
  ReorderThread(h);
  if (h.IsHit()) {
    At a = h.GetAttributes<At>();
    p.c.xy = a.b;
    p.c.z = h.GetRayDesc().TMax - h.GetRayDesc().TMin;
    float4x3 m = h.GetObjectToWorld();
    p.c.w = m[3][1];
  }
  HitObject::Invoke(h, p);
  image[DispatchRaysIndex().xy] = p.c;
}
"""
GLSL_NV = """#version 460
#extension GL_EXT_ray_tracing : require
#extension GL_NV_shader_invocation_reorder : require
layout(binding = 0) uniform accelerationStructureEXT scene;
layout(binding = 1, rgba32f) uniform image2D image;
layout(location = 0) rayPayloadEXT vec4 color;
layout(location = 1) hitObjectAttributeNV vec2 bary;
void main() {
  hitObjectNV h;
  hitObjectRecordMissNV(h, 1u, vec3(0.0), 0.0, vec3(0, 0, 1), 100.0);
  hitObjectTraceRayNV(h, scene, gl_RayFlagsNoneEXT, 0xff, 0, 1, 0, vec3(0.0), 0.0, vec3(0, 0, 1), 100.0, 0);
  reorderThreadNV(h, 1u, 1u);
  if (hitObjectIsHitNV(h)) {
    hitObjectGetAttributesNV(h, 1);
    color.xy = bary;
    color.z = float(hitObjectGetPrimitiveIndexNV(h));
    color.w = hitObjectGetObjectToWorldNV(h)[3][1];
  }
  hitObjectExecuteShaderNV(h, 0);
  imageStore(image, ivec2(gl_LaunchIDEXT.xy), color);
}
"""
SOURCES = {"probe.hlsl": HLSL, "probe.slang": SLANG, "probe.rgen": GLSL_NV}


def _translate(path, name, target):
    source = path / name
    source.write_text(SOURCES[name])
    return crosstl.translate(str(source), backend=target, format_output=False)


def _run(*command):
    if shutil.which(command[0]) is None:
        return None
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    return done


def _spirv(path, assembly):
    text, module = path / "out.spvasm", path / "out.spv"
    text.write_text(assembly)
    if shutil.which("spirv-as") is None:
        pytest.skip("spirv-as is not installed")
    done = subprocess.run(
        ["spirv-as", "--target-env", "vulkan1.3", str(text), "-o", str(module)],
        capture_output=True,
        text=True,
    )
    if "HitObject" in done.stderr or "ShaderInvocationReorderEXT" in done.stderr:
        pytest.skip("this spirv-as does not know hit objects")
    assert done.returncode == 0, done.stderr
    return module


@pytest.mark.parametrize("name", SOURCES)
def test_spirv_has_the_hit_object_instructions(tmp_path, name):
    output = _translate(tmp_path, name, "vulkan")
    for instruction in (
        "OpTypeHitObjectEXT",
        "OpHitObjectRecordMissEXT",
        "OpHitObjectTraceRayEXT",
        "OpReorderThreadWithHitObjectEXT",
        "OpHitObjectIsHitEXT",
        "OpHitObjectGetAttributesEXT",
        "OpHitObjectGetObjectToWorldEXT",
        "OpHitObjectExecuteShaderEXT",
    ):
        assert instruction in output
    assert 'OpExtension "SPV_EXT_shader_invocation_reorder"' in output
    _run("spirv-val", "--target-env", "vulkan1.3", str(_spirv(tmp_path, output)))


@pytest.mark.parametrize("name", SOURCES)
def test_glsl_has_hit_object_functions(tmp_path, name):
    output = _translate(tmp_path, name, "opengl")
    assert "#extension GL_EXT_shader_invocation_reorder : require" in output
    assert "hitObjectEXT h;" in output
    assert "hitObjectAttributeEXT" in output
    assert "dx::" not in output
    assert "inout hitObjectEXT" not in output


@pytest.mark.parametrize("name", SOURCES)
def test_slang_has_its_own_hit_objects(tmp_path, name):
    output = _translate(tmp_path, name, "slang")
    assert "HitObject::TraceRay(" in output
    assert "ReorderThread(h" in output
    assert "h.GetAttributes<" in output
    assert "transpose(h.GetObjectToWorld())" in output or name == "probe.slang"
    assert "dx::" not in output


def test_a_transform_keeps_its_row_and_column(tmp_path):
    assert "h.GetObjectToWorld3x4())[1][3]" in _translate(
        tmp_path, "probe.hlsl", "directx"
    )
    assert "transpose(h.GetObjectToWorld()))[1][3]" in _translate(
        tmp_path, "probe.hlsl", "slang"
    )


@pytest.mark.parametrize("name", SOURCES)
def test_spirv_hit_objects_are_read(tmp_path, name):
    module = _spirv(tmp_path, _translate(tmp_path, name, "vulkan"))
    hlsl = crosstl.translate(str(module), backend="directx", format_output=False)
    for call in (
        "dx::HitObject::TraceRay(",
        "dx::HitObject::MakeMiss(",
        "dx::MaybeReorderThread(h",
        "dx::HitObject::Invoke(h",
        "h.GetAttributes(",
        "h.IsHit()",
    ):
        assert call in hlsl
    # HLSL has no hit object at module scope, where glslang puts a shader's local one.
    assert "static dx::HitObject" not in hlsl


def test_payloads_of_one_name_stay_apart(tmp_path):
    """slangc names the payload variable of every trace after the one in the source."""
    source = tmp_path / "two.spvasm"
    source.write_text("""
        OpCapability RayTracingKHR
        OpExtension "SPV_KHR_ray_tracing"
        OpMemoryModel Logical GLSL450
        OpEntryPoint RayGenerationKHR %main "main" %a %b
        OpName %a "p"
        OpName %b "p"
        %void = OpTypeVoid
        %fn = OpTypeFunction %void
        %float = OpTypeFloat 32
        %ptr = OpTypePointer RayPayloadKHR %float
        %one = OpConstant %float 1
        %a = OpVariable %ptr RayPayloadKHR
        %b = OpVariable %ptr RayPayloadKHR
        %main = OpFunction %void None %fn
        %entry = OpLabel
        OpStore %a %one
        OpStore %b %one
        OpReturn
        OpFunctionEnd
    """)
    output = crosstl.translate(str(source), backend="cgl", format_output=False)
    assert "float p @location(0)" in output
    assert "float p_1 @location(1)" in output


def test_a_copy_of_a_hit_object_is_refused(tmp_path):
    source = tmp_path / "copy.hlsl"
    source.write_text(
        HLSL.replace(
            "n = pick(p.color.x > 1, r);", "n = pick(p.color.x > 1, r); n = h;"
        )
    )
    for target in ("vulkan", "opengl"):
        with pytest.raises(HitObjectUnsupportedError, match="'h' is copied"):
            crosstl.translate(str(source), backend=target, format_output=False)


def test_other_targets_still_refuse(tmp_path):
    for target in ("metal", "wgsl", "cuda"):
        with pytest.raises(HitObjectUnsupportedError):
            _translate(tmp_path, "probe.hlsl", target)
