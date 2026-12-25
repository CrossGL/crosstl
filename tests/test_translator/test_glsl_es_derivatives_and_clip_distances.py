"""GLSL ES output of fine and coarse derivatives and of clip and cull distances."""

import re

import pytest

import crosstl
from crosstl.translator.codegen.glsl_refusals import WebGLLoweringRefused
from tools.coverage import validators

DERIVATIVES = """#version 450
layout(location = 0) in vec4 u;
layout(location = 0) out vec4 c;
void main() {
    c = dFdxFine(u) + dFdyFine(u) + fwidthFine(u) + dFdxCoarse(u) + dFdyCoarse(u) + fwidthCoarse(u) + dFdx(u);
}
"""
DISTANCES = """#version 450
layout(location = 0) in vec4 p;
out float gl_ClipDistance[2];
out float gl_CullDistance[1];
void main() {
    gl_Position = p;
    gl_ClipDistance[0] = p.x;
    gl_ClipDistance[1] = p.y;
    gl_CullDistance[0] = p.z;
}
"""


def translate(tmp_path, source, name, backend):
    path = tmp_path / name
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize("backend", ["gles", "webgl"])
def test_es_output_has_the_plain_derivatives(tmp_path, backend):
    generated = translate(tmp_path, DERIVATIVES, "shader.frag", backend)
    assert not re.search(r"(Fine|Coarse)\(", generated)
    assert generated.count("dFdx(") == 3
    language = "webgl" if backend == "webgl" else "glsl"
    if validators.available(language):
        verdict = validators.validate(language, generated, "fragment")
        assert verdict.accepted, verdict.log


def test_desktop_output_keeps_the_forms(tmp_path):
    generated = translate(tmp_path, DERIVATIVES, "shader.frag", "opengl")
    assert "dFdxFine(" in generated
    assert "fwidthCoarse(" in generated


def test_a_function_of_the_program_is_not_a_derivative(tmp_path):
    source = (
        "shader s { float ddx_fine(float x) { return x + 1.0; }\n"
        "fragment { vec4 main(vec4 u @ U) @ gl_FragColor { return vec4(ddx_fine(u.x)); } } }\n"
    )
    generated = translate(tmp_path, source, "shader.cgl", "gles")
    assert not re.search(r"\bdFdx\(", generated)


def test_gles_output_enables_the_distances(tmp_path):
    generated = translate(tmp_path, DISTANCES, "shader.vert", "gles")
    assert generated.count("#extension GL_EXT_clip_cull_distance : require\n") == 1
    assert "gl_ClipDistance[1] = p.y;" in generated


def test_other_programs_and_desktop_output_enable_nothing(tmp_path):
    plain = re.sub(r".*(Clip|Cull)Distance.*\n", "", DISTANCES)
    assert "#extension" not in translate(tmp_path, plain, "shader.vert", "gles")
    desktop = translate(tmp_path, DISTANCES, "shader.vert", "opengl")
    assert "GL_EXT_clip_cull_distance" not in desktop


def test_webgl_output_refuses_the_distances(tmp_path):
    with pytest.raises(WebGLLoweringRefused, match="gl_ClipDistance"):
        translate(tmp_path, DISTANCES, "shader.vert", "webgl")
