"""Entry points that write a structure through an ``out`` parameter declare its members as GLSL outputs."""

import pytest

import crosstl
from tools.coverage import validators

STRUCTS = """
struct Varyings { vec2 uv @location(0); vec4 position @gl_Position; };
struct Targets { vec4 colour @gl_FragData[0]; vec4 extra @gl_FragData[1]; };
"""
VERTEX = """
void main(vec3 pos @location(0), out Varyings o, out float w @location(3)) {
    o.uv = pos.xy; w = 1.0; o.position = vec4(pos, 1.0);
}"""
HELPER = """
void main(vec3 pos @location(0), out Varyings o) { fill(pos, o); }"""
FRAGMENT = """
void main(Varyings i, out Targets o) {
    o.extra = i.position;
    if (i.uv.x > 0.5) { o.colour = vec4(1.0); return; }
    o.colour = i.uv.xyxy;
}"""


def translate(tmp_path, stage, body, target="opengl", functions=""):
    path = tmp_path / "program.cgl"
    path.write_text(
        f"shader S {{ {STRUCTS} {functions} {stage} {{ {body} }} }}", encoding="utf-8"
    )
    return crosstl.translate(str(path), backend=target, format_output=False)


def accepted(code, stage):
    if validators.available("glsl"):
        verdict = validators.validate("glsl", code, stage)
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize("target", ["opengl", "gles"])
def test_vertex_output_structures_are_outputs(tmp_path, target):
    code = translate(tmp_path, "vertex", VERTEX, target)
    assert "in vec2 uv" not in code and "out vec2 uv;" in code
    assert "uv = pos.xy;" in code and "gl_Position = vec4(pos, 1.0);" in code
    if target == "opengl":
        accepted(code, "vertex")


def test_fragment_output_structures_are_outputs(tmp_path):
    code = translate(tmp_path, "fragment", FRAGMENT)
    assert "layout(location = 1) out vec4 extra;" in code
    assert "in vec4 colour" not in code and "in vec2 uv;" in code
    accepted(code, "fragment")


def test_output_structures_a_helper_fills(tmp_path):
    functions = """void fill(vec3 pos, inout Varyings v) { v.uv = pos.xy; v.position = vec4(pos, 1.0); }"""
    code = translate(tmp_path, "vertex", HELPER, functions=functions)
    assert "out vec2 uv;" in code and "gl_Position = " in code
    accepted(code, "vertex")


@pytest.mark.parametrize(
    "body",
    [
        "Varyings o; fill(pos, o); return o;",
        "Varyings o = made(pos); o.uv += vec2(1.0); return o;",
        "Varyings o; o = made(pos); if (pos.x > 0.0) { return made(pos * 2.0); } return o;",
        "Varyings o = made(pos); Varyings p = o; p.uv = o.uv.yx; return p;",
        "Varyings o; o.uv = pos.xy; o = Varyings(o.uv.yx, vec4(pos, 1.0)); return o;",
    ],
)
def test_output_structures_used_as_a_whole_stay_variables(tmp_path, body):
    functions = """
    void fill(vec3 pos, inout Varyings v) { v.uv = pos.xy; v.position = vec4(pos, 1.0); }
    Varyings made(vec3 pos) { Varyings v; fill(pos, v); return v; }"""
    entry = f"Varyings main(vec3 pos @location(0)) {{ {body} }}"
    code = translate(tmp_path, "vertex", entry, functions=functions)
    main = code[code.index("void main()") :]
    assert "Varyings o" in main or "Varyings p" in main
    assert "gl_Position = " in main
    accepted(code, "vertex")


def test_output_structures_used_by_member_need_no_variable(tmp_path):
    entry = """Varyings main(vec3 pos @location(0)) {
        Varyings o = Varyings(pos.xy, vec4(pos, 1.0)); o.uv += vec2(1.0); return o; }"""
    code = translate(tmp_path, "vertex", entry)
    assert "Varyings o" not in code and "uv += vec2(1.0);" in code
    accepted(code, "vertex")
