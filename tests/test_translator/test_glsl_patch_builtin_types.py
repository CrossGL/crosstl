"""Members of ``gl_in`` and ``gl_out`` and elements of built-in arrays have known types in GLSL output."""

import pytest

import crosstl
from tools.coverage import validators

OVERLOADS = """
float f(float a, float b) { return a + b; }
vec4 f(vec4 a, vec4 b) { return a * b; }
"""
STAGES = {
    "tese": "tessellation-evaluation",
    "tesc": "tessellation-control",
    "geom": "geometry",
}
PROGRAMS = {
    "tese": (
        "tessellation_evaluation",
        """layout(triangles) in;
        in gl_PerVertex { vec4 gl_Position; float gl_PointSize; float gl_ClipDistance[2]; } gl_in[gl_MaxPatchVertices];
        """,
        """gl_Position = f(gl_in[0].gl_Position, gl_in[1].gl_Position);
        gl_PointSize = f(gl_in[1].gl_ClipDistance[1], gl_TessLevelOuter[0]);""",
    ),
    "tesc": (
        "tessellation_control",
        """layout(vertices = 3) out;
        out gl_PerVertex { vec4 gl_Position; } gl_out[];
        """,
        """gl_out[gl_InvocationID].gl_Position = f(gl_in[0].gl_Position, gl_in[1].gl_Position);
        gl_TessLevelOuter[0] = f(gl_out[0].gl_Position.x, gl_in[1].gl_PointSize);""",
    ),
    "geom": (
        "geometry",
        """layout(triangles) in; layout(triangle_strip, max_vertices = 3) out;
        """,
        """gl_Position = f(gl_in[0].gl_Position, gl_in[1].gl_Position);
        gl_PointSize = f(gl_in[2].gl_PointSize, 1.0); EmitVertex();""",
    ),
}


@pytest.mark.parametrize("suffix", PROGRAMS)
def test_per_vertex_members_select_an_overload(tmp_path, suffix):
    stage, declarations, body = PROGRAMS[suffix]
    path = tmp_path / f"program.{suffix}"
    path.write_text(
        f"#version 450\n{declarations}\n{OVERLOADS}\nvoid main() {{ {body} }}\n",
        encoding="utf-8",
    )
    code = crosstl.translate(str(path), backend="opengl", format_output=False)
    assert "f(gl_in[0].gl_Position, gl_in[1].gl_Position);" in code
    assert "crossgl_gl_" not in code
    if validators.available("glsl"):
        verdict = validators.validate("glsl", code, STAGES[suffix])
        assert verdict.accepted, verdict.log
