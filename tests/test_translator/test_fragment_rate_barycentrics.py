"""Barycentric and shading-rate fragment inputs read by name on HLSL and Metal, and the shading-rate flags."""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.metal_varyings import (
    MetalVaryingLinkError,
    varying_user_key,
)
from crosstl.translator.semantics import MetalBarycentricsUnsupportedError
from crosstl.translator.semantics.fragment_rate_barycentrics import SHADING_RATE_FLAGS


def _translate(tmp_path, source, backend, suffix=".frag"):
    path = tmp_path / f"shader{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _compile_metal(tmp_path, code):
    if shutil.which("xcrun") is None:
        return
    source = tmp_path / "out.metal"
    source.write_text(code)
    result = subprocess.run(
        [
            "xcrun",
            "-sdk",
            "macosx",
            "metal",
            "-c",
            str(source),
            "-o",
            str(tmp_path / "out.air"),
        ],
        capture_output=True,
        text=True,
    )
    if "unable to find utility" in result.stderr:
        return
    assert result.returncode == 0, result.stderr


def _barycentric(name):
    return f"""#version 450
#extension GL_EXT_fragment_shader_barycentric : require
layout(location = 0) in vec3 inColor;
layout(location = 0) out vec4 outColor;
float edge() {{ return min({name}.x, min({name}.y, {name}.z)); }}
void main() {{
    outColor = vec4(inColor * {name}, edge());
}}
"""


@pytest.mark.parametrize(
    ("name", "metal", "hlsl"),
    [
        (
            "gl_BaryCoordEXT",
            r"\[\[barycentric_coord\]\]",
            r"float3 \w+\s*:\s*SV_Barycentrics,|SV_Barycentrics\)",
        ),
        (
            "gl_BaryCoordNoPerspEXT",
            r"\[\[barycentric_coord\]\] \[\[center_no_perspective\]\]",
            r"noperspective float3 \w+\s*:\s*SV_Barycentrics1",
        ),
    ],
)
def test_barycentric_reads_become_entry_parameters(tmp_path, name, metal, hlsl):
    source = _barycentric(name)
    metal_code = _translate(tmp_path, source, "metal")
    assert not re.search(rf"\b{name}\b", metal_code), metal_code
    assert re.search(metal, metal_code), metal_code
    _compile_metal(tmp_path, metal_code)
    hlsl_code = _translate(tmp_path, source, "directx")
    assert not re.search(rf"\b{name}\b", hlsl_code), hlsl_code
    assert re.search(hlsl, hlsl_code), hlsl_code


BOTH = """#version 450
#extension GL_EXT_fragment_shader_barycentric : require
layout(location = 0) out vec4 outColor;
void main() { outColor = vec4(gl_BaryCoordEXT + gl_BaryCoordNoPerspEXT, 1.0); }
"""


def test_both_barycentric_interpolations_take_two_hlsl_indices(tmp_path):
    code = _translate(tmp_path, BOTH, "directx")
    assert re.search(r"float3 \w+\s*:\s*SV_Barycentrics,", code), code
    assert re.search(r"noperspective float3 \w+\s*:\s*SV_Barycentrics1\)", code), code


def test_both_barycentric_interpolations_are_refused_on_metal(tmp_path):
    with pytest.raises(MetalBarycentricsUnsupportedError) as caught:
        _translate(tmp_path, BOTH, "metal")
    assert caught.value.code == "project.translate.metal-barycentrics-unsupported"


SHADING_RATE = """#version 450
#extension GL_EXT_fragment_shading_rate : require
layout(location = 0) out vec4 outColor;
void main() {
    int h = (gl_ShadingRateEXT & gl_ShadingRateFlag4HorizontalPixelsEXT) != 0 ? 4 : 1;
    int v = (gl_ShadingRateEXT & gl_ShadingRateFlag2VerticalPixelsEXT) != 0 ? 2 : 1;
    outColor = vec4(float(h), float(v), 0.0, 1.0);
}
"""


def test_shading_rate_reads_and_flags_reach_hlsl(tmp_path):
    code = _translate(tmp_path, SHADING_RATE, "directx")
    assert re.search(r"uint \w+\s*:\s*SV_ShadingRate", code), code
    assert not re.search(r"\bgl_ShadingRate", code), code
    # D3D12_SHADING_RATE encodes log2(width) << 2 | log2(height), the bits of the GLSL flags.
    assert re.search(r"& 8\)", code) and re.search(r"& 1\)", code), code


RATE_ASSEMBLY = """
OpCapability Shader
OpCapability FragmentShadingRateKHR
OpExtension "SPV_KHR_fragment_shading_rate"
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %main "main" %rate %out
OpExecutionMode %main OriginUpperLeft
OpDecorate %rate BuiltIn ShadingRateKHR
OpDecorate %rate Flat
OpDecorate %out Location 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%u = OpTypeInt 32 0
%inptr = OpTypePointer Input %u
%outptr = OpTypePointer Output %u
%rate = OpVariable %inptr Input
%out = OpVariable %outptr Output
%main = OpFunction %void None %fn
%b = OpLabel
%value = OpLoad %u %rate
OpStore %out %value
OpReturn
OpFunctionEnd
"""


@pytest.mark.parametrize(
    "suffix,source",
    [
        (".frag", SHADING_RATE),
        (
            ".ps.hlsl",
            "uint PSMain(uint rate : SV_ShadingRate) : SV_Target0 { return rate; }",
        ),
        (".spvasm", RATE_ASSEMBLY),
    ],
)
def test_shading_rate_is_refused_on_metal(tmp_path, suffix, source):
    with pytest.raises(MetalVaryingLinkError, match="gl_ShadingRateEXT") as caught:
        _translate(tmp_path, source, "metal", suffix)
    assert "rasterization rate map" in str(caught.value)
    assert "texture or buffer" in str(caught.value)
    assert caught.value.missing_capabilities == ("metal.stage-varying-link",)


@pytest.mark.parametrize(
    "key,expected", [({"location": 3}, "locn3"), ({"user_name": "rate"}, "rate")]
)
def test_rate_is_not_an_interpolated_value(key, expected):
    with pytest.raises(MetalVaryingLinkError, match="shading rate"):
        varying_user_key("sv_ShadingRate", **key)
    assert varying_user_key("ShadingRate", **key) == expected


def test_host_provided_rate_uses_pixel_coordinates_on_metal(tmp_path):
    source = """
    Texture2D<uint> rates : register(t0);
    uint PSMain(float4 pos : SV_Position) : SV_Target0 {
        return rates.Load(int3(pos.xy, 0));
    }
    """
    code = _translate(tmp_path, source, "metal", ".ps.hlsl")
    assert "pos [[position]]" in code
    assert "texture2d<uint> rates [[texture(0)]]" in code
    assert "rates.read(" in code and "pos.xy" in code
    _compile_metal(tmp_path, code)


def test_shading_rate_flags_keep_their_glsl_names(tmp_path):
    code = _translate(tmp_path, SHADING_RATE, "opengl")
    assert "gl_ShadingRateFlag4HorizontalPixelsEXT" in code


def test_shading_rate_flag_values_match_the_extension():
    assert SHADING_RATE_FLAGS == {
        "gl_ShadingRateFlag2VerticalPixelsEXT": 1,
        "gl_ShadingRateFlag4VerticalPixelsEXT": 2,
        "gl_ShadingRateFlag2HorizontalPixelsEXT": 4,
        "gl_ShadingRateFlag4HorizontalPixelsEXT": 8,
    }
