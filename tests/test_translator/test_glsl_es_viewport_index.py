"""GLSL ES output of ``gl_ViewportIndex``, and the place of its ``#extension`` lines."""

import pytest

import crosstl
from crosstl.translator.codegen.glsl_refusals import OpenGLLoweringRefused

GEOMETRY = """#version 450
#extension GL_ARB_viewport_array : enable
layout(triangles) in;
layout(triangle_strip, max_vertices = 3) out;
void main() {
    gl_ViewportIndex = gl_PrimitiveIDIn;
    gl_Position = vec4(0.0);
    EmitVertex();
}
"""
FRAGMENT = """#version 450
layout(location = 0) out vec4 o;
void main() { o = vec4(gl_ViewportIndex); }
"""
VERTEX = """#version 450
#extension GL_ARB_shader_viewport_layer_array : enable
void main() { gl_Position = vec4(0.0); gl_ViewportIndex = gl_InstanceID; }
"""
ES = (
    GEOMETRY.replace("450", "320 es")
    .replace("GL_ARB_viewport_array", "GL_OES_viewport_array")
    .replace("enable", "require")
)
LATE_EXTENSION = """#version 450
precision mediump float;
#extension GL_EXT_fragment_invocation_density : enable
layout(location = 0) out vec4 o;
void main() { o = vec4(gl_FragSizeEXT, 0, 1); }
"""


def translate(tmp_path, source, name, backend):
    path = tmp_path / name
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize(
    "source, name", [(GEOMETRY, "s.geom"), (FRAGMENT, "s.frag"), (ES, "s.geom")]
)
def test_gles_output_enables_the_extension(tmp_path, source, name):
    generated = translate(tmp_path, source, name, "gles")
    assert generated.startswith(
        "#version 320 es\n#extension GL_OES_viewport_array : require\n"
    )
    assert generated.count("#extension") == 1


def test_desktop_output_has_the_variable_in_its_core(tmp_path):
    generated = translate(tmp_path, ES, "s.geom", "opengl")
    assert "GL_OES_viewport_array" not in generated


def test_a_vertex_shader_cannot_write_it(tmp_path):
    with pytest.raises(OpenGLLoweringRefused, match="gl_ViewportIndex"):
        translate(tmp_path, VERTEX, "s.vert", "gles")


def test_extensions_precede_the_precision_statements(tmp_path):
    generated = translate(tmp_path, LATE_EXTENSION, "s.frag", "gles")
    assert generated.index("#extension") < generated.index("precision")


def test_the_refusal_of_a_base_vertex_names_the_option(tmp_path):
    source = "float4 main(uint id : SV_VertexID) : SV_Position { return id; }\n"
    with pytest.raises(OpenGLLoweringRefused, match="zero_base_vertex"):
        translate(tmp_path, source, "s.vert.hlsl", "gles")
