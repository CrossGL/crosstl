"""Helper functions that read a stage input which the entry point holds in a local variable.

An entry point takes a structure without nested ones, matrices or arrays where the target needs that, and copies it
into the declared structure. Its helpers read that structure by name, so they receive the copy.
"""

import re

import pytest

import crosstl
from tools.coverage import validators

BLOCK = """
#version 450
layout(location = 0) in Terrain { vec2 uv; mat2 turn; vec3 position; float weight[2]; } vertex_in;
layout(location = 8) in flat int extra;
layout(location = 0) out vec4 color;
float height(int i) { return vertex_in.position.y * vertex_in.weight[i]; }
float shade(float x) { return x + height(1) + vertex_in.turn[1].x; }
float shade(int x) { return float(x + extra); }
float unused(vec3 vertex_in) { return vertex_in.x; }
void main() { color = vec4(shade(2.0), shade(3), unused(vec3(1)), vertex_in.uv.x); }
"""
CLIPPED = """
#version 450
in float gl_ClipDistance[2];
layout(location = 0) in Terrain { vec2 uv; } vertex_in;
layout(location = 0) out vec4 color;
float cut() { return gl_ClipDistance[1] + vertex_in.uv.y; }
void main() { color = vec4(cut()); }
"""
NESTED = """
shader main {
    struct Surface { vec2 uv @ TEXCOORD0; mat2 turn @ TEXCOORD1; };
    struct FragmentInput { Surface surface; vec3 position @ TEXCOORD4; };
    fragment {
        vec3 shade() { return input.position + vec3(input.surface.uv, input.surface.turn[1].x); }
        vec4 main(FragmentInput input) @ gl_FragColor { return vec4(shade(), 1.0); }
    }
}
"""
SOURCES = {"block.frag": BLOCK, "clipped.frag": CLIPPED, "nested.cgl": NESTED}
LANGUAGES = {
    "directx": "hlsl",
    "opengl": "glsl",
    "slang": "slang",
    "vulkan": "spirv",
    "wgsl": "wgsl",
}


def _translate(tmp_path, name, target):
    path = tmp_path / name
    path.write_text(SOURCES[name].lstrip(), encoding="utf-8")
    return crosstl.translate(str(path), target, format_output=False)


@pytest.mark.parametrize("target", LANGUAGES)
@pytest.mark.parametrize("name", ["block.frag", "nested.cgl"])
def test_a_helper_reads_the_copied_input(tmp_path, name, target):
    language = LANGUAGES[target]
    code = _translate(tmp_path, name, target)
    if not validators.available(language):
        pytest.skip(f"no {language} compiler")

    result = validators.validate(language, code, "fragment")

    assert result.accepted, result.log


@pytest.mark.parametrize("name", SOURCES)
def test_metal_helpers_take_the_copied_input(tmp_path, name):
    code = _translate(tmp_path, name, "metal")
    helpers, entry = code.split("fragment float4")
    functions = re.findall(r"^\w+ \w+\(([^)]*)\) \{\n(.*?)^\}", helpers, re.M | re.S)

    assert functions
    for parameters, body in functions:
        if "input" in body:
            received = re.search(r"\bFragmentInput (cgl_input\w*)", parameters)[1]
            assert set(re.findall(r"\w*input\w*", body)) == {received}
    assert "FragmentInput input;" in entry
    assert re.search(r"\w+\((?:\w[\w.]*, )?input\)", entry)
