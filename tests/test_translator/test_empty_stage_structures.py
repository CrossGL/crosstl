"""Entry points that take or return a structure without members, as Skia's Metal shaders do."""

import pytest

import crosstl
from tools.coverage import validators

SOURCE = """#include <metal_stdlib>
using namespace metal;
struct Uniforms { half4 green; half4 red; };
struct Inputs {};
struct Outputs { half4 color [[color(0)]]; };
struct Position { float4 place [[position]]; };
half shade(Inputs given, half scale) { (void)given; return scale; }
fragment Outputs paint(Inputs _in [[stage_in]], constant Uniforms& u [[buffer(0)]],
                       bool front [[front_facing]]) {
    Outputs out;
    out.color = (front ? u.green : u.red) * shade(_in, 0.5h);
    return out;
}
vertex Position place(Inputs _in [[stage_in]], uint id [[vertex_id]]) {
    Position p;
    p.place = float4(float(id), 0.0, 0.0, 1.0);
    return p;
}
"""
COUNTING = """#include <metal_stdlib>
using namespace metal;
struct Nothing {};
fragment Nothing count(device atomic_uint& seen [[buffer(0)]], float4 at [[position]]) {
    Nothing none;
    if (at.x < 2.0f) { return none; }
    atomic_fetch_add_explicit(&seen, 1u, memory_order_relaxed);
    return none;
}
"""


LANGUAGES = {
    "directx": "hlsl",
    "opengl": "glsl",
    "vulkan": "spirv",
    "wgsl": "wgsl",
    "slang": "slang",
}


def _check(tmp_path, source, target, stage):
    path = tmp_path / "shader.metal"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target)
    language = LANGUAGES[target]
    if not validators.available(language):
        pytest.skip(f"no {language} compiler")
    result = validators.validate(language, code, stage)
    assert result.accepted, result.log
    return code


@pytest.mark.parametrize("stage", ["fragment", "vertex"])
@pytest.mark.parametrize("target", LANGUAGES)
def test_an_empty_stage_input_is_no_input(tmp_path, target, stage):
    _check(tmp_path, SOURCE, target, stage)


@pytest.mark.parametrize("target", LANGUAGES)
def test_an_entry_point_can_return_an_empty_structure(tmp_path, target):
    code = _check(tmp_path, COUNTING, target, "fragment")
    if target in {"directx", "opengl"}:
        assert "return;" in code
