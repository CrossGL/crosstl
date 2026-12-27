"""Comparisons with a texel offset in a shadow texture array, which GLSL ES makes with gradients."""

import re

import pytest

import crosstl
from tools.coverage import validators

FRAGMENT = """#version 450
layout(binding = 0) uniform sampler2DArrayShadow shadows;
layout(location = 0) in vec4 u;
layout(location = 0) out vec4 o;
float at(vec4 p) { return textureOffset(shadows, p, ivec2(1, -1)); }
void main() { o = vec4(at(u) + textureOffset(shadows, u, ivec2(2, 0))); }
"""
VERTEX = """#version 450
layout(binding = 0) uniform sampler2DArrayShadow shadows;
layout(location = 0) in vec4 u;
void main() { gl_Position = vec4(textureOffset(shadows, u, ivec2(2, 0))); }
"""
SEPARATE = """Texture2DArray<float> shadows : register(t0);
SamplerComparisonState state : register(s0);
float4 main(float4 u : U) : SV_Target {
    return shadows.SampleCmp(state, u.xyz, u.w, int2(1, 0));
}
"""


def translate(tmp_path, source, name, backend):
    path = tmp_path / name
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def accepted(generated, stage, backend):
    language = "webgl" if backend == "webgl" else "glsl"
    if validators.available(language):
        verdict = validators.validate(language, generated, stage)
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize("backend", ["gles", "webgl"])
@pytest.mark.parametrize(
    "source, name", [(FRAGMENT, "s.frag"), (SEPARATE, "s.frag.hlsl")]
)
def test_a_fragment_shader_takes_the_gradients_of_the_place(
    tmp_path, backend, source, name
):
    generated = translate(tmp_path, source, name, backend)
    assert not re.search(r"\btextureOffset\(", generated)
    calls = re.findall(r"textureGradOffset\(.*dFdx\(.*dFdy\(", generated)
    assert len(calls) == (2 if name == "s.frag" else 1)
    accepted(generated, "fragment", backend)


@pytest.mark.parametrize("backend", ["gles", "webgl"])
def test_a_vertex_shader_samples_the_base_level(tmp_path, backend):
    generated = translate(tmp_path, VERTEX, "s.vert", backend)
    assert "vec2(0.0), vec2(0.0), ivec2(2, 0))" in generated
    accepted(generated, "vertex", backend)


def test_desktop_output_keeps_the_call(tmp_path):
    generated = translate(tmp_path, FRAGMENT, "s.frag", "opengl")
    assert generated.count("textureOffset(shadows") == 2
    accepted(generated, "fragment", "opengl")
