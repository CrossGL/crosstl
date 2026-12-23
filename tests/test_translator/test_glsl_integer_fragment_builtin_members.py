"""Fragment input structure members that read a built-in GLSL declares with another scalar type.

GLSL declares ``gl_Layer``, ``gl_ViewportIndex`` and ``gl_ShadingRateEXT`` as ``int`` and
``gl_FragFullyCoveredNV`` as ``bool`` (GLSL 4.60 section 7.1, GL_EXT_fragment_shading_rate,
GL_NV_conservative_raster_underestimation), while HLSL's ``SV_RenderTargetArrayIndex``,
``SV_ViewportArrayIndex``, ``SV_ShadingRate`` and ``SV_InnerCoverage`` are ``uint``. An entry parameter
already read the built-in converted; a member of the input structure read it bare, so
``input.layer & 1u`` became ``gl_Layer & 1u``, which GLSL ES rejects because it has no implicit
conversions (GLSL ES 3.20 section 4.1.10). GLSL ES has no ``gl_FragFullyCoveredNV`` at all, so a
GLSL ES program reading it is refused.
"""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.glsl_refusals import OpenGLLoweringRefused

LAYER_MEMBER_HLSL = """
struct PSInput {
    float4 pos : SV_Position;
    uint layer : SV_RenderTargetArrayIndex;
};

float4 PSMain(PSInput input) : SV_Target {
    return float4(float(input.layer & 1u), 0.0, 0.0, 1.0);
}
"""

ALL_MEMBERS_HLSL = """
struct PSInput {
    float4 pos : SV_Position;
    uint layer : SV_RenderTargetArrayIndex;
    uint viewport : SV_ViewportArrayIndex;
    uint rate : SV_ShadingRate;
    uint covered : SV_InnerCoverage;
};

float4 PSMain(PSInput input) : SV_Target {
    return float4(float(input.layer & 1u), float(input.viewport & 1u),
                  float(input.rate & 1u), float(input.covered & 1u));
}
"""

INNER_COVERAGE_HLSL = """
float4 PSMain(float4 pos : SV_Position, uint covered : SV_InnerCoverage) : SV_Target {
    return float4(float(covered & 1u), 0.0, 0.0, 1.0);
}
"""

INT_LAYER_CGL = """
shader IntLayerInput {
    struct FragmentInput {
        vec2 uv;
        int layer @ gl_Layer;
    }
    struct FragmentOutput {
        vec4 color;
    }
    fragment {
        FragmentOutput main(FragmentInput input) {
            FragmentOutput output;
            output.color = vec4(input.uv, float(input.layer & 1), 1.0);
            return output;
        }
    }
}
"""


def _translate(tmp_path, source, suffix, backend):
    path = tmp_path / f"shader{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _validate(tmp_path, code):
    if shutil.which("glslangValidator") is None:
        return
    path = tmp_path / "out.frag"
    path.write_text(code)
    result = subprocess.run(
        ["glslangValidator", "-S", "frag", str(path)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("backend", ["gles", "opengl"])
def test_unsigned_layer_member_reads_converted_builtin(tmp_path, backend):
    code = _translate(tmp_path, LAYER_MEMBER_HLSL, ".hlsl", backend)

    assert "(uint(gl_Layer) & 1u)" in code
    assert "(gl_Layer & 1u)" not in code
    _validate(tmp_path, code)


def test_unsigned_members_of_int_and_bool_builtins_read_converted(tmp_path):
    code = _translate(tmp_path, ALL_MEMBERS_HLSL, ".hlsl", "opengl")

    for builtin in (
        "gl_Layer",
        "gl_ViewportIndex",
        "gl_ShadingRateEXT",
        "gl_FragFullyCoveredNV",
    ):
        assert f"(uint({builtin}) & 1u)" in code
        assert f"({builtin} & 1u)" not in code
    _validate(tmp_path, code)


def test_int_layer_member_reads_builtin_unconverted(tmp_path):
    code = _translate(tmp_path, INT_LAYER_CGL, ".cgl", "gles")

    assert "(gl_Layer & 1)" in code
    assert "int(gl_Layer)" not in code
    _validate(tmp_path, code)


@pytest.mark.parametrize("source", [ALL_MEMBERS_HLSL, INNER_COVERAGE_HLSL])
def test_gles_refuses_full_coverage_input(tmp_path, source):
    with pytest.raises(
        OpenGLLoweringRefused,
        match="'gl_FragFullyCoveredNV' does not exist in GLSL ES",
    ):
        _translate(tmp_path, source, ".hlsl", "gles")


def test_desktop_full_coverage_input_starts_at_glsl_430(tmp_path):
    code = _translate(tmp_path, INNER_COVERAGE_HLSL, ".hlsl", "opengl")

    assert code.startswith("#version 430 core")
    assert "#extension GL_NV_conservative_raster_underestimation : require" in code
    assert "uint(gl_FragFullyCoveredNV)" in code
    _validate(tmp_path, code)
