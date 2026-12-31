"""GLSL hit objects (GL_EXT_shader_invocation_reorder) reach HLSL as Shader Model 6.9's ``dx::HitObject``.

See :mod:`crosstl.backend.GLSL.hit_objects`. DXC validates the output when it is installed and knows ``lib_6_9``.
"""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.semantics import HitObjectUnsupportedError
from crosstl.translator.semantics.hlsl_ray_interfaces import (
    RayInterfaceUnsupportedError,
)

EVERY_FUNCTION = """#version 460
#extension GL_EXT_ray_tracing : enable
#extension GL_EXT_shader_invocation_reorder : enable
layout(binding = 0, set = 0) uniform accelerationStructureEXT scene;
layout(binding = 1, set = 0, rgba8) uniform image2D image;
layout(location = 0) rayPayloadEXT vec4 color;
layout(location = 1) hitObjectAttributeEXT vec2 bary;
void main() {
  vec3 o = vec3(gl_LaunchIDEXT.xy, 0.0), d = vec3(0, 0, 1);
  hitObjectEXT h;
  hitObjectRecordEmptyEXT(h);
  if (hitObjectIsEmptyEXT(h)) hitObjectRecordMissEXT(h, gl_RayFlagsNoneEXT, 1u, o, 0.1, d, 50.0);
  color = vec4(1.0);
  if (gl_LaunchIDEXT.x > 4u) hitObjectTraceReorderExecuteEXT(h, scene, 0u, 0xffu, 0u, 1u, 0u, o, 0.1, d, 50.0, 0);
  else hitObjectTraceReorderExecuteEXT(h, scene, 0u, 0xffu, 0u, 1u, 0u, o, 0.1, d, 50.0, 3u, 2u, 0);
  hitObjectTraceRayEXT(h, scene, 0u, 0xffu, 0u, 1u, 0u, o, 0.1, d, 50.0, 0);
  int id = -1;
  mat4x3 m = mat4x3(1.0);
  if (hitObjectIsHitEXT(h)) {
    hitObjectGetAttributesEXT(h, 1);
    id = hitObjectGetInstanceIdEXT(h) + hitObjectGetInstanceCustomIndexEXT(h) + hitObjectGetPrimitiveIndexEXT(h) - hitObjectGetGeometryIndexEXT(h);
    m = hitObjectGetObjectToWorldEXT(h) + hitObjectGetWorldToObjectEXT(h);
    hitObjectSetShaderBindingTableRecordIndexEXT(h, hitObjectGetShaderBindingTableRecordIndexEXT(h) + 1u);
  }
  hitObjectReorderExecuteEXT(h, 0);
  hitObjectReorderExecuteEXT(h, 1u, 1u, 0);
  reorderThreadEXT(1u, 1u);
  float t = hitObjectGetRayTMaxEXT(h) - hitObjectGetRayTMinEXT(h) + float(hitObjectGetHitKindEXT(h) + hitObjectGetRayFlagsEXT(h));
  vec3 p = hitObjectGetWorldRayOriginEXT(h) + t * hitObjectGetWorldRayDirectionEXT(h) + hitObjectGetObjectRayOriginEXT(h) + hitObjectGetObjectRayDirectionEXT(h);
  imageStore(image, ivec2(gl_LaunchIDEXT.xy), color + vec4(m * vec4(p, 1.0), float(id)) + vec4(bary, 0.0, 0.0));
}
"""

HEADER = """#version 460
#extension GL_EXT_ray_tracing : enable
#extension GL_EXT_shader_invocation_reorder : enable
layout(binding = 0, set = 0) uniform accelerationStructureEXT scene;
layout(binding = 1, set = 0, rgba8) uniform image2D image;
struct Payload { vec4 color; };
layout(location = 3) rayPayloadEXT Payload shared_payload;
"""


def _translate(tmp_path, source, target="directx"):
    path = tmp_path / "raygen.rgen"
    path.write_text(source)
    return crosstl.translate(str(path), target, format_output=False)


def _flat(text):
    return re.sub(r"\s+", " ", text)


def _compile(tmp_path, hlsl):
    dxc = shutil.which("dxc")
    if dxc is None:
        return
    help_text = subprocess.run([dxc, "--help"], capture_output=True, text=True).stdout
    if "lib_6_9" not in help_text:
        return
    path = tmp_path / "raygen.hlsl"
    path.write_text(hlsl)
    result = subprocess.run(
        [dxc, "-T", "lib_6_9", "-Fo", str(tmp_path / "raygen.dxil"), str(path)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_every_hit_object_function_has_its_hlsl_form(tmp_path):
    hlsl = _translate(tmp_path, EVERY_FUNCTION)
    flat = _flat(hlsl)
    for expected in (
        "h = dx::HitObject::MakeNop();",
        "if (h.IsNop())",
        "h = dx::HitObject::MakeMiss(RAY_FLAG_NONE, 1u, crossgl_ray_desc(o, 0.1, d, 50.0));",
        "dx::MaybeReorderThread(h);",
        "dx::MaybeReorderThread(h, 3u, 2u);",
        "dx::MaybeReorderThread(1u, 1u);",
        "h.SetShaderTableIndex((h.GetShaderTableIndex() + 1u));",
        "h.GetRayTCurrent()",
        # GLSL's instance id is Direct3D's instance index, its custom index Direct3D's instance id.
        "uint(int(h.GetInstanceIndex())) + uint(int(h.GetInstanceID()))",
    ):
        assert expected in flat, expected
    assert "EXT" not in hlsl
    _compile(tmp_path, hlsl)


def test_hit_object_variables_are_passed_as_local_copies(tmp_path):
    source = HEADER + """void main() {
    hitObjectEXT h;
    shared_payload.color = vec4(0.0);
    hitObjectTraceRayEXT(h, scene, 0u, 0xffu, 0u, 1u, 0u, vec3(0.0), 0.1, vec3(0.0, 0.0, 1.0), 50.0, 3);
    hitObjectExecuteShaderEXT(h, 3);
    imageStore(image, ivec2(gl_LaunchIDEXT.xy), shared_payload.color);
}
"""
    hlsl = _translate(tmp_path, source)
    assert (
        "{ Payload crossgl_shared_payload_1 = shared_payload; "
        "dx::HitObject::Invoke(h, crossgl_shared_payload_1); "
        "shared_payload = crossgl_shared_payload_1; }"
    ) in _flat(hlsl)
    _compile(tmp_path, hlsl)


def test_a_payload_location_without_a_variable_is_refused(tmp_path):
    source = HEADER + """void main() {
    hitObjectEXT h;
    hitObjectRecordEmptyEXT(h);
    hitObjectExecuteShaderEXT(h, 1);
}
"""
    with pytest.raises(RayInterfaceUnsupportedError):
        _translate(tmp_path, source)


def test_targets_without_hit_objects_refuse_them(tmp_path):
    with pytest.raises(HitObjectUnsupportedError):
        _translate(tmp_path, EVERY_FUNCTION, "wgsl")


def test_every_function_reaches_metal(tmp_path):
    metal = _translate(tmp_path, EVERY_FUNCTION, "metal")
    assert "hitObject" not in metal and "dx::" not in metal
    assert "reorder" not in metal.lower()
    for call in ("empty_hit()", "make_miss(", "trace_hit(", "set_hit_record("):
        assert f"crossgl_{call}" in metal
    # hitObjectTraceReorderExecuteEXT traces and runs the shader.
    kernel = metal[metal.index("kernel void") :]
    assert kernel.count("crossgl_trace_hit(") == 3
    assert kernel.count("crossgl_invoke_hit(") == 4
