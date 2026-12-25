"""``textureGatherOffsets`` with its array of offsets written in the call, on every target with fragment shaders."""

import re

import pytest

import crosstl
from tools.coverage import validators

SOURCE = """#version 450
layout(location = 0) in vec4 u;
layout(location = 0) out vec4 c;
layout(binding = 0) uniform sampler2D s;
layout(binding = 1) uniform sampler2DShadow d;
void main() {
    c = textureGatherOffsets(s, u.xy, ivec2[4](ivec2(0), ivec2(1, 0), ivec2(2, 3), ivec2(-3)), 1);
    c += textureGatherOffsets(d, u.xy, 0.5, ivec2[](ivec2(0), ivec2(1, 0), ivec2(2, 3), ivec2(-3)));
}
"""
LANGUAGES = {"opengl": "glsl", "gles": "glsl", "directx": "hlsl", "vulkan": "spirv"}


@pytest.mark.parametrize(
    "backend",
    ["metal", "directx", "opengl", "gles", "webgl", "vulkan", "wgsl", "slang"],
)
def test_each_offset_is_a_gather_of_its_own(tmp_path, backend):
    path = tmp_path / "shader.frag"
    path.write_text(SOURCE)
    generated = crosstl.translate(str(path), backend=backend, format_output=False)
    if backend != "vulkan":
        assert len(re.findall(r"\)\.w\b", generated)) >= 8
    language = LANGUAGES.get(backend, backend)
    if validators.available(language):
        verdict = validators.validate(language, generated, "fragment")
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize(
    "gather",
    [
        "textureGather(s, u.xy)",
        "textureGatherOffset(s, u.xy, ivec2(1), 2)",
        "textureGatherOffsets(s, u.xy, ivec2[4](ivec2(0), ivec2(1), ivec2(2), ivec2(3)))",
    ],
)
def test_metal_binds_the_sampler_of_a_texture_only_gathered(tmp_path, gather):
    path = tmp_path / "shader.frag"
    path.write_text(
        "#version 450\nlayout(location = 0) in vec4 u;\nlayout(location = 0) out vec4 c;\n"
        "layout(binding = 2) uniform sampler2D s;\n"
        f"vec4 four(vec4 u) {{ return {gather}; }}\nvoid main() {{ c = four(u) + {gather}; }}\n"
    )
    generated = crosstl.translate(str(path), backend="metal", format_output=False)
    assert "sampler sSampler [[sampler(2)]]" in generated
    if validators.available("metal"):
        verdict = validators.validate("metal", generated, "fragment")
        assert verdict.accepted, verdict.log
