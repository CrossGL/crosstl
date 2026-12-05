"""GLSL input writes interpolateAtCentroid, interpolateAtSample and interpolateAtOffset under their CrossGL names.

CrossGL spells the interpolation functions as GLSL does, and the HLSL, Slang and SPIR-V importers and the SPIR-V,
HLSL and Slang generators all use those names. The GLSL importer renamed them to ``interpolate_at_*``, which no
generator but GLSL's lowers, so a GLSL fragment shader that interpolated at a sample failed to translate to SPIR-V
and HLSL.
"""

import re
import shutil
import subprocess

import pytest

import crosstl

SOURCE = """#version 450 core
layout(location = 0) in vec4 sampleColor;
layout(location = 1) in vec2 offset;
layout(location = 0) out vec4 color;

void main() {
    color = interpolateAtSample(sampleColor, gl_SampleID)
        + interpolateAtOffset(sampleColor, offset)
        + interpolateAtCentroid(sampleColor);
}
"""


def _translate(tmp_path, backend):
    path = tmp_path / "shader.frag"
    path.write_text(SOURCE, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def test_crossgl_keeps_the_glsl_names(tmp_path):
    crossgl = _translate(tmp_path, "cgl")
    for name in ("interpolateAtSample", "interpolateAtOffset", "interpolateAtCentroid"):
        assert f"{name}(" in crossgl
    assert "interpolate_at_" not in crossgl


def test_spirv_lowers_the_interpolation_functions(tmp_path):
    assembly = _translate(tmp_path, "vulkan")
    for instruction in (
        "InterpolateAtSample",
        "InterpolateAtOffset",
        "InterpolateAtCentroid",
    ):
        assert re.search(
            rf"= OpExtInst %\w+ %\w+ {instruction} ", assembly
        ), instruction
    if not (shutil.which("spirv-as") and shutil.which("spirv-val")):
        pytest.skip("SPIRV-Tools are not on PATH")
    source = tmp_path / "shader.spvasm"
    source.write_text(assembly, encoding="utf-8")
    binary = tmp_path / "shader.spv"
    for command in (
        ["spirv-as", "--target-env", "vulkan1.1", str(source), "-o", str(binary)],
        ["spirv-val", "--target-env", "vulkan1.1", str(binary)],
    ):
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        assert result.returncode == 0, result.stdout + result.stderr


def test_glsl_round_trip_keeps_the_interpolation_functions(tmp_path):
    glsl = _translate(tmp_path, "opengl")
    assert "interpolateAtSample(sampleColor, gl_SampleID)" in glsl
    assert "interpolateAtOffset(sampleColor, offset)" in glsl
    assert "interpolateAtCentroid(sampleColor)" in glsl
