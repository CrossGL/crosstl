"""Helpers take one combined sampler parameter per (texture, sampler) pair in GLSL output."""

import json
import re

import pytest

import crosstl
from crosstl.translator.artifact_contracts import COMBINED_SAMPLER_PREFIX
from tools.coverage import validators

RESOURCES = """
Texture2D<float4> t : register(t0);
Texture2D<float> d : register(t1);
Texture2D<float4> layers[3] : register(t2);
Texture3D<float4> volume : register(t5);
SamplerState p : register(s0);
SamplerState q : register(s1);
SamplerComparisonState c : register(s2);
SamplerState states[2] : register(s3);
"""

# name: (helpers, result, text the GLSL holds)
CASES = {
    "two samplers of a texture parameter": (
        "float4 both(Texture2D<float4> x, SamplerState a, SamplerState b, float2 uv) {"
        " return x.Sample(a, uv) + x.Sample(b, uv); }",
        "both(t, p, q, uv) + both(t, q, p, uv)",
        ["texture(x, uv) + texture(x_b, uv)", "both(t, uv, t_q) + both(t_q, uv, t)"],
    ),
    "two module samplers": (
        "float4 both(Texture2D<float4> x, float2 uv) { return x.Sample(p, uv) + x.Sample(q, uv); }",
        "both(layers[i], uv) + both(t, uv)",
        ["both(layers[i], uv, layers_q[i])", "both(t, uv, t_q)"],
    ),
    "comparison, sample and fetch": (
        "float4 depths(Texture2D<float> x, float2 uv) {"
        " return x.SampleCmpLevelZero(c, uv, 0.5) + x.Load(int3(0, 0, 0)) + x.Sample(p, uv); }",
        "depths(d, uv)",
        ["vec4 depths(sampler2DShadow x, vec2 uv, sampler2D x_p)", "texelFetch(x_p,"],
    ),
    "module texture through nested sampler parameters": (
        "float4 inner(SamplerState s, float2 uv) { return t.SampleLevel(s, uv, 0.0); }"
        "float4 outer(SamplerState s, float2 uv) { return inner(s, uv) * 2; }",
        "outer(p, uv) + outer(q, uv) + inner(p, uv)",
        ["outer(uv, t) + outer(uv, t_q)", "inner(uv, t)"],
    ),
    "sampler selected at run time through a parameter": (
        "float4 one(Texture2D<float4> x, SamplerState s, float2 uv) { return x.Sample(s, uv); }"
        "float4 viaModule(SamplerState s, float2 uv) { return t.Sample(s, uv); }",
        "one(t, states[i], uv) + viaModule(states[i], uv) + one(t, p, uv)",
        [
            "one(t_states[i], uv)",
            "viaModule(uv, t_states[i])",
            "sampler2D t_states[2];",
        ],
    ),
    "texture and sampler selected at run time": (
        "float4 one(Texture2D<float4> x, SamplerState s, float2 uv) { return x.Sample(s, uv); }",
        "layers[i].Sample(states[i & 1], uv) + one(layers[2], states[i], uv)",
        [
            "sampler2D layers_states[2][3];",
            "layers_states[(i & 1)][i]",
            "one(layers_states[i][2], uv)",
        ],
    ),
    "overloads for other textures": (
        "float4 f(Texture2D<float4> x, float2 uv) { return x.Sample(p, uv) + x.Sample(q, uv); }"
        "float4 f(Texture3D<float4> x, float2 uv) { return x.Sample(p, float3(uv, 0)); }",
        "f(t, uv) + f(volume, uv)",
        ["f(t, uv, t_q) + f(volume, uv)"],
    ),
}


def _translate(tmp_path, helpers, result, backend):
    path = tmp_path / "shader.hlsl"
    path.write_text(
        f"{RESOURCES}{helpers}\nfloat4 main(float2 uv : TEXCOORD0, "
        f"nointerpolation int i : INDEX) : SV_Target {{ return {result}; }}"
    )
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize("backend", ["opengl", "gles"])
@pytest.mark.parametrize("case", CASES)
def test_helpers_take_a_sampler_per_pair(tmp_path, case, backend):
    helpers, result, expected = CASES[case]
    generated = _translate(tmp_path, helpers, result, backend)
    for text in expected:
        assert text in generated, generated
    language = "glsl" if backend == "opengl" else backend
    if validators.available(language):
        verdict = validators.validate(language, generated, "fragment")
        assert verdict.accepted, verdict.log


def test_header_lists_the_pairs_that_callers_pass(tmp_path):
    helpers, result, _expected = CASES["texture and sampler selected at run time"]
    generated = _translate(tmp_path, helpers, result, "opengl")
    header = re.search(re.escape(COMBINED_SAMPLER_PREFIX.strip()) + r"(.*)", generated)
    assert {
        "uniform": "layers_states",
        "texture": "layers",
        "sampler": "states",
        "samplerArray": True,
        "shadow": False,
    } in json.loads(header.group(1))["pairs"]
