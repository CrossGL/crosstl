"""The coverage mask after the depth test, and depth tests before the shader, in every language that has them."""

import pytest

import crosstl
from crosstl.translator.semantics.post_depth_coverage import (
    PostDepthCoverageUnsupportedError,
)
from tools.coverage import validators

METAL = """
#include <metal_stdlib>
using namespace metal;
[[early_fragment_tests]] fragment float4 shade(uint mask [[sample_mask, post_depth_coverage]],
                                               float4 position [[position]]) {
  return RESULT;
}
"""
SOURCES = {
    "mask.metal": METAL.replace("RESULT", "float4(popcount(mask))"),
    "mask.hlsl": (
        """
[[vk::post_depth_coverage]] [earlydepthstencil]
float4 main(uint mask : SV_Coverage) : SV_Target { return countbits(mask); }
"""
    ),
    "mask.frag": (
        """#version 460
#extension GL_ARB_post_depth_coverage : require
layout(post_depth_coverage) in;
layout(location = 0) out vec4 color;
void main() { color = vec4(bitCount(gl_SampleMaskIn[0])); }
"""
    ),
    "mask.slang": (
        """
[shader("fragment")] [postdepthcoverage]
float4 main(uint mask : SV_Coverage) : SV_Target { return float4(countbits(mask)); }
"""
    ),
    "mask.rs": (
        """#![no_std]
use spirv_std::spirv;
use spirv_std::glam::Vec4;
#[spirv(fragment(early_fragment_tests, post_depth_coverage))]
pub fn main(#[spirv(sample_mask)] mask: [u32; 1], color: &mut Vec4) {
    *color = Vec4::splat(mask[0].count_ones() as f32);
}
"""
    ),
}
# What each target writes for the early tests and for the mask.
FORMS = {
    "metal": (
        "[[early_fragment_tests]] fragment",
        "[[sample_mask, post_depth_coverage]]",
    ),
    "opengl": ("layout(early_fragment_tests) in;", "layout(post_depth_coverage) in;"),
    "vulkan": ("EarlyFragmentTests", "PostDepthCoverage"),
    "slang": ("[earlydepthstencil]", "[postdepthcoverage]"),
    "rust": ("fragment(early_fragment_tests, post_depth_coverage)",),
}
LANGUAGES = {
    "opengl": "glsl",
    "vulkan": "spirv",
    "slang": "slang",
    "directx": "hlsl",
    "wgsl": "wgsl",
}


def translate(tmp_path, name, source, target):
    path = tmp_path / name
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


def assert_valid(target, code):
    language = LANGUAGES.get(target)
    if language is None or not validators.available(language):
        return
    verdict = validators.validate(language, code, "fragment")
    assert verdict.accepted, verdict.log


@pytest.mark.parametrize("name", SOURCES)
@pytest.mark.parametrize("target", FORMS)
def test_the_mask_is_the_one_after_the_tests(tmp_path, name, target):
    code = translate(tmp_path, name, SOURCES[name], target)
    for form in FORMS[target]:
        assert form in code
    assert_valid(target, code)


@pytest.mark.parametrize("name", SOURCES)
def test_spirv_input_keeps_the_mask(tmp_path, name):
    module = translate(tmp_path, name, SOURCES[name], "vulkan")
    code = translate(tmp_path, "module.spvasm", module, "metal")
    for form in FORMS["metal"]:
        assert form in code


@pytest.mark.parametrize("name", ["mask.metal", "mask.frag"])
def test_glsl_es_requires_its_own_extension(tmp_path, name):
    code = translate(tmp_path, name, SOURCES[name], "gles")
    assert code.count("post_depth_coverage : require") == 1
    assert "#extension GL_EXT_post_depth_coverage : require" in code
    assert "layout(early_fragment_tests) in;" in code
    assert_valid("opengl", code)


@pytest.mark.parametrize("name", SOURCES)
@pytest.mark.parametrize("target", ["directx", "wgsl"])
def test_a_target_with_the_mask_before_the_tests_refuses(tmp_path, name, target):
    with pytest.raises(PostDepthCoverageUnsupportedError):
        translate(tmp_path, name, SOURCES[name], target)


@pytest.mark.parametrize("target", ["directx", "wgsl"])
def test_a_mask_that_nobody_reads_is_no_obstacle(tmp_path, target):
    code = translate(
        tmp_path, "unread.metal", METAL.replace("RESULT", "position"), target
    )
    assert ("[earlydepthstencil]" in code) == (target == "directx")
    assert "early_depth_test" not in code
    assert_valid(target, code)


COUNTER = """#version 460
layout(early_fragment_tests) in;
layout(std430, binding = 0) buffer Counter { uint count; };
layout(location = 0) out vec4 color;
void main() { STATEMENT color = vec4(1.0); }
"""


@pytest.mark.parametrize(
    "statement, seen",
    [("atomicAdd(count, 1u);", True), ("discard;", True), ("", False)],
)
def test_wgsl_asks_for_early_tests_where_they_can_be_seen(tmp_path, statement, seen):
    source = COUNTER.replace("STATEMENT", statement)
    if not seen:
        source = source.replace("buffer Counter", "readonly buffer Counter")
    code = translate(tmp_path, "counter.frag", source, "wgsl")
    assert ("@early_depth_test(force)" in code) == seen
    assert_valid("wgsl", code)
    if seen:
        again = translate(tmp_path, "counter.wgsl", code, "vulkan")
        assert "EarlyFragmentTests" in again
        assert_valid("vulkan", again)
