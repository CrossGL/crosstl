"""HLSL output of GLSL's interpolation functions.

The GLSL importer writes ``interpolateAtSample``, ``interpolateAtCentroid`` and ``interpolateAtOffset`` as CrossGL's
``interpolate_at_sample``, ``interpolate_at_centroid`` and ``interpolate_at_offset``, which HLSL output refused as
foreign calls. They lower to ``EvaluateAttributeAtSample``, ``EvaluateAttributeCentroid`` and
``EvaluateAttributeSnapped``; the pixel offset of an offset interpolation becomes the ``int2`` in sixteenths of a
pixel that ``EvaluateAttributeSnapped`` takes (:mod:`crosstl.translator.codegen.hlsl_interpolation_offsets`).
"""

from __future__ import annotations

import shutil
import subprocess

import pytest

import crosstl

GLSL = """#version 460
layout(location = 0) in vec2 a0;
layout(location = 1) flat in int k;
layout(location = 0) out vec4 color;
void main() {
    vec2 r = interpolateAtOffset(a0, vec2(0.25, -0.125));
    vec2 s = interpolateAtSample(a0, k);
    vec2 c = interpolateAtCentroid(a0);
    color = vec4(r + s, c);
}
"""

HLSL = """struct PSIn { float2 a0 : TEXCOORD0; };
float4 PSMain(PSIn input) : SV_Target0 {
    float2 r = EvaluateAttributeSnapped(input.a0, int2(4, -2));
    float2 c = EvaluateAttributeCentroid(input.a0);
    float2 s = EvaluateAttributeAtSample(input.a0, 1);
    return float4(r + s, c);
}
"""


def _translate(tmp_path, source, name):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="directx", format_output=False)


def test_glsl_interpolation_functions_lower_to_evaluate_attribute(tmp_path):
    code = _translate(tmp_path, GLSL, "shader.frag")
    assert "EvaluateAttributeAtSample(input.a0, " in code
    assert "EvaluateAttributeCentroid(input.a0)" in code
    assert "interpolate" not in code


def test_pixel_offset_becomes_sixteenths_of_a_pixel(tmp_path):
    code = _translate(tmp_path, GLSL, "shader.frag")
    assert (
        "EvaluateAttributeSnapped(input.a0, "
        "int2(clamp(floor((float2(0.25, -0.125)) * 16.0), -8.0, 7.0)))" in code
    )


def test_hlsl_integer_offset_is_kept(tmp_path):
    code = _translate(tmp_path, HLSL, "shader.hlsl")
    assert "EvaluateAttributeSnapped(input.a0, int2(4, -2))" in code
    assert "EvaluateAttributeCentroid(input.a0)" in code
    assert "EvaluateAttributeAtSample(input.a0, 1)" in code


@pytest.mark.skipif(shutil.which("dxc") is None, reason="dxc is not available")
@pytest.mark.parametrize(
    ("source", "name"), [(GLSL, "shader.frag"), (HLSL, "shader.hlsl")]
)
@pytest.mark.parametrize("spirv", [False, True])
def test_dxc_compiles_the_interpolations(tmp_path, source, name, spirv):
    shader = tmp_path / "out.hlsl"
    shader.write_text(_translate(tmp_path, source, name), encoding="utf-8")
    command = [shutil.which("dxc"), "-T", "ps_6_6", "-E", "PSMain", str(shader)]
    command += ["-spirv", "-fspv-target-env=vulkan1.2"] if spirv else []
    command += ["-Fo", str(tmp_path / "shader.out")]
    result = subprocess.run(
        command, capture_output=True, text=True, timeout=120, check=False
    )
    assert result.returncode == 0, result.stderr
