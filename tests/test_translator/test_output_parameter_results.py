"""Stage outputs that a program writes through ``out`` parameters, in Mojo output."""

import pytest

import crosstl

VERTEX = """shader m { vertex { void main(vec3 p @location(0), out vec4 position @gl_Position, out vec2 uv @location(0)) {
    if (p.x > 1.0) { position = vec4(0.0); uv = vec2(1.0); return; }
    uv = p.xy; position = vec4(p, 1.0); } } }"""
FRAGMENT = """shader m { fragment { void main(vec2 uv @location(0), out vec4 colour @location(0), out float z @gl_FragDepth) {
    colour = vec4(uv, 0.0, 1.0); z = 0.5; } } }"""
STRUCTURE = """shader m { struct V { vec4 position @gl_Position; vec2 uv @location(0); };
    vertex { void main(vec3 p @location(0), out V o) { o.uv = p.xy; o.position = vec4(p, 1.0); } } }"""


@pytest.mark.parametrize(
    ("source", "signature", "result", "returns"),
    (
        (VERTEX, "-> VertexOutputs:", "return VertexOutputs(position, uv)", 2),
        (FRAGMENT, "-> FragmentOutputs:", "return FragmentOutputs(colour, z)", 1),
        (STRUCTURE, "-> V:", "return o", 1),
    ),
    ids=("vertex", "fragment", "structure"),
)
def test_the_stage_returns_its_outputs(tmp_path, source, signature, result, returns):
    path = tmp_path / "shader.cgl"
    path.write_text(source)
    code = crosstl.translate(str(path), backend="mojo", format_output=False)
    assert signature in code
    assert code.count(result) == returns
