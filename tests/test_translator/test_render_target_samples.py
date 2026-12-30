"""The positions of the render target's samples, which HLSL and MSL ask a function for."""

import re

import pytest

import crosstl
from tools.coverage import validators

METAL = """#include <metal_stdlib>
using namespace metal;
fragment float4 shade(float4 at [[position]], uint sid [[sample_id]], constant uint& which [[buffer(0)]]) {
  auto p = get_sample_position(INDEX);
  return float4(p, get_sample_position(INDEX));
}
"""
HLSL = """float4 main(float4 at : SV_Position, uint sid : SV_SampleIndex, uint which : W) : SV_Target {
  float2 p = GetRenderTargetSamplePosition(INDEX);
  return float4(p, GetRenderTargetSamplePosition(INDEX));
}
"""


def _translate(tmp_path, suffix, source, target):
    path = tmp_path / f"shader{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


def _check(language, code):
    if validators.available(language):
        verdict = validators.validate(language, code, "fragment")
        assert verdict.accepted, validators.first_error(verdict.log, language)


@pytest.mark.parametrize("target", ["opengl", "gles"])
@pytest.mark.parametrize(
    "suffix, source, offset", [(".metal", METAL, ""), (".frag.hlsl", HLSL, " - 0.5")]
)
@pytest.mark.parametrize("index", ["sid", "uint(sid)"])
def test_the_shaded_sample(tmp_path, suffix, source, offset, target, index):
    code = _translate(tmp_path, suffix, source.replace("INDEX", index), target)
    assert re.search(rf"vec2 p = \(?gl_SamplePosition{re.escape(offset)}\)?;", code)
    _check({"opengl": "glsl"}.get(target, target), code)


def test_any_sample_in_the_other_language(tmp_path):
    code = _translate(tmp_path, ".metal", METAL.replace("INDEX", "which + 1"), "hlsl")
    assert re.search(r"float2 p = .*GetRenderTargetSamplePosition\(.*\+ 0\.5\);", code)
    assert "float(0)" not in code
    _check("hlsl", code)
    code = _translate(
        tmp_path, ".frag.hlsl", HLSL.replace("INDEX", "which + 1"), "metal"
    )
    assert re.search(
        r"float2 p = float2\(get_sample_position\(uint\(.*\)\)\) - 0\.5;", code
    )


@pytest.mark.parametrize("target", ["hlsl", "metal"])
@pytest.mark.parametrize("suffix, source", [(".metal", METAL), (".frag.hlsl", HLSL)])
def test_the_same_language_keeps_its_call(tmp_path, suffix, source, target):
    code = _translate(tmp_path, suffix, source.replace("INDEX", "sid"), target)
    same = (target == "metal") == (suffix == ".metal")
    assert ("0.5" not in code) == same


@pytest.mark.parametrize("target", ["opengl", "vulkan", "slang", "wgsl"])
def test_another_sample_is_refused_where_no_function_gives_it(tmp_path, target):
    with pytest.raises((ValueError, NotImplementedError), match="get_sample_position"):
        _translate(tmp_path, ".metal", METAL.replace("INDEX", "which"), target)
