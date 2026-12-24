"""Parameters and locals of a GLSL source that hide a stage variable or a buffer block's member."""

import re

import pytest

import crosstl
from tools.coverage import validators

LANGUAGES = {"opengl": "glsl", "directx": "hlsl", "vulkan": "spirv"}
FRAGMENT = """#version 460
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 colour;
layout(std430, binding = 0) buffer Data { float data[]; };
vec2 scaled(vec2 uv, float k) { return uv * k; }
void main() {
    vec2 sum = uv;
    { vec2 uv = uv * 2.0, next = uv + 1.0; sum += uv + next; }
    { float data = 2.0; sum.x += data; }
    sum.y += data[1];
    for (int uv = 0; uv < 3; uv++) sum.x += float(uv);
    if (sum.x > 2.0) { float uv = sum.x; sum.y += uv; }
    else if (sum.x > 1.0) { float uv = sum.y; sum.x += uv; }
    else sum += uv;
    while (sum.x > 9.0) { vec2 uv = sum; sum -= uv.yx; }
    switch (int(sum.x)) { case 0: vec2 uv = sum; sum += uv; break; default: sum -= 1.0; }
    sum += scaled(uv, 2.0);
    vec4 uv = vec4(sum, sum);
    colour = uv;
}
"""
VERTEX = """#version 460
layout(location = 0) in vec3 position;
layout(location = 0) out vec3 normal;
vec3 doubled(vec3 normal) { return normal * 2.0; }
void main() {
    { vec3 normal = position; gl_Position = vec4(normal, 1.0); }
    normal = doubled(position);
}
"""


def translate(tmp_path, source, target, suffix):
    path = tmp_path / f"program.{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


def test_a_hidden_input_is_read_only_outside_the_scope(tmp_path):
    code = translate(tmp_path, FRAGMENT, "cgl", "frag")
    code = re.sub(r"[ \n]+", " ", code)
    for expected in (
        "vec2 scaled(vec2 uv_1, float k) { return (uv_1 * k); }",
        "vec2 sum = input.uv;",
        "vec2 uv_2 = (input.uv * 2.0); vec2 next = (uv_2 + 1.0); sum += (uv_2 + next);",
        "float data_1 = 2.0; sum.x += data_1;",
        ".data[1];",
        "for (int uv_3 = 0; (uv_3 < 3); (uv_3++)) { sum.x += float(uv_3); }",
        "float uv_4 = sum.x; sum.y += uv_4;",
        "float uv_5 = sum.y; sum.x += uv_5;",
        "else { sum += input.uv; }",
        "vec2 uv_6 = sum; sum -= uv_6.yx;",
        "case 0: vec2 uv_7 = sum; sum += uv_7; break; default: sum -= 1.0;",
        "scaled(input.uv, 2.0)",
        "vec4 uv_8 = vec4(sum, sum); colour = uv_8;",
    ):
        assert expected in code
    assert " data[1]" not in code


def test_a_hidden_vertex_output_is_written_only_outside_the_scope(tmp_path):
    code = translate(tmp_path, VERTEX, "cgl", "vert")
    assert "return (normal_1 * 2.0);" in code
    assert "vec3 normal_2 = input.position;" in code
    assert "output.gl_Position = vec4(normal_2, 1.0);" in code
    assert "output.normal = doubled(input.position);" in code


@pytest.mark.parametrize("target", ["opengl", "directx", "vulkan", "slang"])
@pytest.mark.parametrize(
    "source,suffix,stage",
    [(FRAGMENT, "frag", "fragment"), (VERTEX, "vert", "vertex")],
)
def test_programs_that_hide_globals_compile(tmp_path, source, suffix, stage, target):
    code = translate(tmp_path, source, target, suffix)
    language = LANGUAGES.get(target, target)
    if validators.available(language):
        verdict = validators.validate(language, code, stage)
        assert verdict.accepted, verdict.log
