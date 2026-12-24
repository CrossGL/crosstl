"""WebGL and GLSL ES output leave out the global resources no stage uses when the language lacks their type."""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.glsl_refusals import (
    OpenGLLoweringRefused,
    WebGLLoweringRefused,
)

SOURCE = """
TextureCubeArray<float4> probes : register(t0); Texture2D<float4> colour : register(t1);
SamplerState state : register(s0); StructuredBuffer<float4> lights : register(t2);
RWTexture2D<float4> history : register(u1);
float4 light(uint i) {{ return lights[i]; }}
float4 main(float4 p : SV_Position, float2 uv : TEXCOORD0) : SV_Target {{
    return {value};
}}
"""


def translate(tmp_path, value, source=SOURCE, backend="webgl"):
    path = tmp_path / "probe.hlsl"
    path.write_text(source.format(value=value))
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    validator = shutil.which("glslangValidator")
    if validator:
        shader = tmp_path / "probe.frag"
        shader.write_text(code)
        result = subprocess.run(
            [validator, str(shader)], capture_output=True, text=True, check=False
        )
        assert result.returncode == 0, result.stdout + code
    return code


def test_unused_resources_are_left_out(tmp_path):
    code = translate(tmp_path, "colour.Sample(state, uv)")
    assert "uniform sampler2D colour;" in code
    for name in ("probes", "lights", "history", "light("):
        assert name not in code


@pytest.mark.parametrize(
    "value, message",
    [
        ("probes.Sample(state, float4(uv, 1, 0))", r"'probes' \(samplerCubeArray\)"),
        ("light(1)", "'lights'"),
        ("history[uint2(p.xy)]", "imageLoad"),
    ],
)
def test_used_resources_are_refused(tmp_path, value, message):
    with pytest.raises(WebGLLoweringRefused, match=message):
        translate(tmp_path, value)


GLES_SOURCE = """
Texture1D<float4> ramp : register(t0); Texture2D<float4> colour : register(t1);
RWTexture1D<float4> line_image : register(u2); RWTexture2D<unorm float4> packed_image : register(u3);
SamplerState state : register(s0);
float4 main(float4 p : SV_Position, float2 uv : TEXCOORD0) : SV_Target {{ return {value}; }}
"""


def test_gles_leaves_out_unused_resources(tmp_path):
    code = translate(tmp_path, "colour.Sample(state, uv)", GLES_SOURCE, "gles")
    assert "layout(binding = 1) uniform sampler2D colour;" in code
    for name in ("ramp", "line_image", "packed_image"):
        assert name not in code


def test_gles_refuses_used_1d_textures(tmp_path):
    with pytest.raises(OpenGLLoweringRefused, match="sampler1D"):
        translate(tmp_path, "ramp.Sample(state, uv.x)", GLES_SOURCE, "gles")
