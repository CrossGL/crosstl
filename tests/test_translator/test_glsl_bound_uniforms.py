"""Module-scope uniforms of plain types with a binding are uniform blocks in GLSL, whose default block has none."""

import re

import pytest

import crosstl
from tests.test_translator.test_nested_member_placement_registers import (
    _run_glsl_on_vulkan,
)

WGSL = """
struct Params { a: f32, b: vec3<f32> }
@group(0) @binding(0) var<storage, read_write> o: array<f32>;
@group(0) @binding(3) var<uniform> TYPES;
@compute @workgroup_size(1) fn main() { o[0] = READ; }
"""


def translate(tmp_path, source, suffix, target="opengl"):
    path = tmp_path / f"program.{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize(
    "declaration, read, value",
    [
        ("u: vec4<f32>", "u.y", 1.0),
        ("u: f32", "u", 0.0),
        ("u: array<vec4<f32>, 3>", "u[1].z", 6.0),
        ("u: mat4x4<f32>", "u[2].w", 11.0),
        # The structure takes 32 bytes, with ``b`` at byte 16.
        ("u: array<Params, 2>", "u[1].b.y", 13.0),
        ("u: Params", "u.b.x", 4.0),
    ],
)
def test_bound_uniforms_keep_their_binding(tmp_path, declaration, read, value):
    source = WGSL.replace("TYPES", declaration).replace("READ", read)
    code = translate(tmp_path, source, "wgsl")
    assert re.search(r"binding = 3\) uniform \w+ \{", code), code
    values = {4 * word: float(word) for word in range(16)}
    assert _run_glsl_on_vulkan(tmp_path, code, values) == value


def test_other_uniforms_keep_their_declaration(tmp_path):
    source = """shader P {
        uniform sampler2D image @binding(2); uniform float loose; uniform vec4 bound @set(1) @binding(4);
        fragment { vec4 main() @gl_FragColor { return bound * loose + texture(image, vec2(0.5)); } } }"""
    code = translate(tmp_path, source, "cgl")
    assert "uniform float loose;" in code and "uniform sampler2D image;" in code
    assert "CROSSGL_BINDING(1, 4, 4)) uniform bound_block {" in code, code
    # WebGL's host sets uniforms by name.
    assert "uniform vec4 bound;" in translate(tmp_path, source, "cgl", "webgl")
