"""A local or parameter may hide a global texture, sampler or image of the same name."""

import re

import pytest

import crosstl
from tools.coverage import validators

HLSL = """
Texture2D t : register(t0);
SamplerState s : register(s0);
StructuredBuffer<float4> values : register(t1);
struct Pair { float t; float s; };
float twice(float t) { return t * 2; }
Pair pair(float t, float s) { Pair p; p.t = t; p.s = s; return p; }
float4 look(float2 p) { return t.Sample(s, p); }
float4 main(float2 uv : TEXCOORD) : SV_Target {
    float4 c = t.Sample(s, uv) * twice(uv.x);
    {
        float t = uv.x;
        t += 1;
        c *= t;
    }
    for (int s = 0; s < 3; s++) c += s;
    Pair p = pair(1, 2);
    c += p.t * t.Sample(s, uv) * p.s + values[0];
    float values = c.x;
    float t = values;
    return look(uv) * t + c;
}
"""
LANGUAGES = {
    "opengl": "glsl",
    "gles": "gles",
    "vulkan": "spirv",
    "slang": "slang",
    "wgsl": "wgsl",
    "metal": "metal",
    "directx": "hlsl",
}


def translate(tmp_path, name, source, backend):
    path = tmp_path / name
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize("backend", LANGUAGES)
def test_hidden_resources_keep_their_uses(tmp_path, backend):
    generated = translate(tmp_path, "shader.hlsl", HLSL, backend)
    if backend == "opengl":
        assert "float twice(float t_1)" in generated
        assert re.search(r"float (t_\d+) = uv\.x;\s+\1 = \(\1 \+ 1\)", generated)
        assert len(re.findall(r"texture\(t, ", generated)) == 3
    language = LANGUAGES[backend]
    if validators.available(language):
        verdict = validators.validate(language, generated, "fragment")
        assert verdict.accepted, verdict.log


def test_programs_without_hidden_resources_keep_their_names(tmp_path):
    source = HLSL.replace("Texture2D t ", "Texture2D image ")
    source = source.replace("t.Sample(s, ", "image.Sample(linear_sampler, ")
    source = source.replace("SamplerState s ", "SamplerState linear_sampler ")
    source = source.replace("float values = c.x;", "").replace("t = values", "t = c.x")
    generated = translate(tmp_path, "shader.hlsl", source, "opengl")
    assert "float twice(float t)" in generated
    assert not re.search(r"\b[ts]_\d\b", generated)


def test_crossgl_output_keeps_the_names(tmp_path):
    assert "_1" not in translate(tmp_path, "shader.hlsl", HLSL, "cgl")


ADDED = """
Texture2D<float4> t : register(t0);
SamplerState s : register(s0);
StructuredBuffer<float4> b : register(t1);
float4 main(float2 uv : TEXCOORD0, nointerpolation int k : TEXCOORD1) : SV_Target {
    uint64_t wide = (uint64_t)k * 3ULL;
    return t.Gather(s, uv) + b[k] + (float)(wide >> 3);
}
"""


def test_functions_that_the_translation_adds_hide_no_resource(tmp_path):
    """The multiplication of 64-bit integers that WebGL gets has a parameter ``b``."""
    generated = translate(tmp_path, "shader.hlsl", ADDED, "webgl")
    assert re.search(r"uvec2 cgl_wide_mul\(uvec2 \w+, uvec2 b_1\)", generated)
    if validators.available("webgl"):
        verdict = validators.validate("webgl", generated, "fragment")
        assert verdict.accepted, verdict.log
