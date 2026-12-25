"""A swizzle of a depth comparison repeats the one value it returns (``d.SampleCmp(c, uv, ref).xxx``)."""

import re

import pytest

import crosstl
from tools.coverage import validators

HLSL = """
Texture2D<float> d : register(t0);
SamplerComparisonState c : register(s0);
float4 main(float2 uv : TEXCOORD0) : SV_Target {
    return d.SampleCmpLevelZero(c, uv, 0.5).xxxx + float4(d.SampleCmp(c, uv, 0.5).rrr, 1.0);
}
"""
LANGUAGES = {
    "opengl": "glsl",
    "gles": "gles",
    "webgl": "webgl",
    "vulkan": "spirv",
    "slang": "slang",
    "wgsl": "wgsl",
    "metal": "metal",
    "rust": "rust",
}


@pytest.mark.parametrize("backend", LANGUAGES)
def test_comparison_results_are_repeated(tmp_path, backend):
    path = tmp_path / "shader.hlsl"
    path.write_text(HLSL)
    generated = crosstl.translate(str(path), backend=backend, format_output=False)
    assert not re.search(r"\)\.(xxxx|rrr)\b", generated)
    language = LANGUAGES[backend]
    if validators.available(language):
        verdict = validators.validate(language, generated, "fragment")
        assert verdict.accepted, verdict.log


def test_gathered_comparisons_stay_vectors(tmp_path):
    path = tmp_path / "shader.hlsl"
    path.write_text(
        HLSL.replace("d.SampleCmpLevelZero(c, uv, 0.5)", "d.GatherCmp(c, uv, 0.5)")
    )
    generated = crosstl.translate(str(path), backend="gles", format_output=False)
    assert "textureGather(d, uv, 0.5).xxxx" in generated


@pytest.mark.parametrize("backend", ["opengl", "gles"])
def test_a_returned_comparison_fills_the_output_vector(tmp_path, backend):
    path = tmp_path / "shader.metal"
    path.write_text(
        "#include <metal_stdlib>\nusing namespace metal;\n"
        "struct V { float4 position [[position]]; float2 uv; };\n"
        "fragment float4 f(V in [[stage_in]], depth2d<float> d [[texture(0)]],\n"
        "                  sampler s [[sampler(0)]]) {\n"
        "    return d.sample_compare(s, in.uv, 0.5);\n}\n"
    )
    generated = crosstl.translate(str(path), backend=backend, format_output=False)
    assert "fragColor = vec4(texture(d, vec3(uv, 0.5)));" in generated
    language = LANGUAGES[backend]
    if validators.available(language):
        verdict = validators.validate(language, generated, "fragment")
        assert verdict.accepted, verdict.log


STORES = """
#include <metal_stdlib>
using namespace metal;
struct V { float4 position [[position]]; float2 uv; };
float4 twice(float4 value) { return value * 2.0; }
fragment float4 f(V in [[stage_in]], depth2d<float> d [[texture(0)]],
                  sampler s [[sampler(0)]], sampler plain [[sampler(1)]]) {
    float4 a = d.sample_compare(s, in.uv, 0.5);
    a = d.sample_compare(s, in.uv, 0.25);
    a.xyz = in.uv.x;
    a += float4(1.0) * d.sample_compare(s, in.uv, 0.75);
    a += twice(d.sample_compare(s, in.uv, 0.125));
    a += twice(d.sample(plain, in.uv));
    return a;
}
"""


@pytest.mark.parametrize("backend", sorted(set(LANGUAGES) - {"rust"}))
def test_scalars_fill_the_vectors_they_are_stored_in(tmp_path, backend):
    path = tmp_path / "shader.metal"
    source = STORES
    if backend == "slang":
        # Slang output refuses a sample of a depth texture without a comparison.
        source = source.replace("a += twice(d.sample(plain, in.uv));", "")
    path.write_text(source)
    generated = crosstl.translate(str(path), backend=backend, format_output=False)
    language = LANGUAGES[backend]
    if validators.available(language):
        verdict = validators.validate(language, generated, "fragment")
        assert verdict.accepted, verdict.log
    if backend == "wgsl":
        assert generated.count("vec4<f32>(textureSampleCompare(") == 4
        assert "vec3<f32>(in_.uv.x)" in generated
