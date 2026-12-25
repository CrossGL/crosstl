"""Integer operands of texture sampling calls are converted to floating point, as the source languages do."""

import re

import pytest

import crosstl
from crosstl.translator import parse
from crosstl.translator.semantics.texture_float_operands import convert_texture_operands
from tools.coverage import validators

HLSL = """
Texture2D<float4> t : register(t0);
Texture2D<float> d : register(t1);
TextureCube<float4> k : register(t2);
Texture2DArray<float4> a : register(t3);
SamplerState s : register(s0);
SamplerComparisonState c : register(s1);
cbuffer Params : register(b0) {{ int lod; uint3 q; }};
float4 main(float2 uv : TEXCOORD0) : SV_Target {{ int e = 2; return {value}; }}
"""
# name: (HLSL value, call in GLSL)
CASES = {
    "literal level": ("t.SampleLevel(s, uv, 0)", "textureLod(t, uv, 0.0)"),
    "variable level": ("t.SampleLevel(s, uv, e)", "textureLod(t, uv, float(e))"),
    "bias": ("t.SampleBias(s, uv, lod)", "texture(t, uv, float(lod))"),
    "level and offset": (
        "t.SampleLevel(s, uv, 1, int2(1, 0))",
        "textureLodOffset(t, uv, 1.0, ivec2(1, 0))",
    ),
    "coordinate": ("t.Sample(s, q.xy)", "texture(t, vec2(q.xy))"),
    "scalar coordinate": (
        "t.SampleLevel(s, 0.5, 1)",
        "textureLod(t, vec2(0.5), 1.0)",
    ),
    "array coordinate": (
        "a.SampleLevel(s, 0, 1)",
        "textureLod(a, vec3(0.0), 1.0)",
    ),
    "cube level": (
        "k.SampleLevel(s, float3(uv, 1), 0)",
        "textureLod(k, vec3(uv, 1), 0.0)",
    ),
    "gradients": (
        "t.SampleGrad(s, uv, int2(1, 0), 0)",
        "textureGrad(t, uv, vec2(ivec2(1, 0)), vec2(0.0))",
    ),
    "reference": (
        "float4(d.SampleCmpLevelZero(c, uv, 1), 0, 0, 1)",
        "textureLod(d, vec3(uv, 1.0), 0.0)",
    ),
    "variable reference": (
        "float4(d.SampleCmp(c, uv, e), 0, 0, 1)",
        "texture(d, vec3(uv, float(e)))",
    ),
    "gathered reference": ("d.GatherCmp(c, uv, 1)", "textureGather(d, uv, 1.0)"),
    "gather component": ("t.GatherGreen(s, q.xy)", "textureGather(t, vec2(q.xy), 1)"),
}
LANGUAGES = {
    "opengl": "glsl",
    "gles": "gles",
    "vulkan": "spirv",
    "slang": "slang",
    "wgsl": "wgsl",
    "metal": "metal",
}


def _translate(tmp_path, value, backend):
    path = tmp_path / "shader.hlsl"
    path.write_text(HLSL.format(value=value))
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize("case", CASES)
def test_glsl_converts_integer_operands(tmp_path, case):
    value, expected = CASES[case]
    # The Vulkan form of a separate texture and sampler is a macro around the texture.
    generated = re.sub(
        r"CROSSGL_SAMPLED\(\w+\(\w+, \w+\), (\w+)\)",
        r"\1",
        _translate(tmp_path, value, "opengl"),
    )
    assert expected in generated


@pytest.mark.parametrize("backend", LANGUAGES)
@pytest.mark.parametrize("case", CASES)
def test_converted_operands_are_valid(tmp_path, case, backend):
    generated = _translate(tmp_path, CASES[case][0], backend)
    language = LANGUAGES[backend]
    if not validators.available(language):
        pytest.skip(f"no {language} validator")
    verdict = validators.validate(language, generated, "fragment")
    assert verdict.accepted, verdict.log


def test_hlsl_and_crossgl_keep_the_operands(tmp_path):
    assert "t.SampleLevel(s, uv, 0)" in _translate(
        tmp_path, "t.SampleLevel(s, uv, 0)", "directx"
    )
    assert "textureLod(t, s, uv, 0)" in _translate(
        tmp_path, "t.SampleLevel(s, uv, 0)", "cgl"
    )


def test_a_function_named_like_a_sampling_call_is_left_alone(tmp_path):
    program = parse("""shader S {
            sampler2D t;
            vec4 textureLod(sampler2D x, int a, int b) { return vec4(0.0); }
            fragment { vec4 main() @gl_FragColor { return textureLod(t, 1, 2); } }
        }""")
    before = repr(program.stages)
    convert_texture_operands(program, "wgsl")
    assert repr(program.stages) == before
