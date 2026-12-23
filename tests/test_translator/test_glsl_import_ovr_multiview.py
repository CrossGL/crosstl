"""GL_OVR_multiview sources: ``gl_ViewID_OVR`` imports as CrossGL's view index, and the view count reaches GLSL output.

GLSL ES 3.00 and WebGL 2 read the multiview view index as ``uint gl_ViewID_OVR`` (GL_OVR_multiview2), and a vertex
shader states the view count with ``layout(num_views = N) in;``. The GLSL importer writes the read as
``uint(gl_ViewIndex)``, CrossGL's view index, so HLSL, Metal, Slang and SPIR-V output read their own system value
instead of an undeclared ``gl_ViewID_OVR``. GLSL and WebGL output write the view count back under
GL_OVR_multiview2, which lets a vertex stage that states it read the view index.
"""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.glsl_refusals import (
    OpenGLLoweringRefused,
    WebGLLoweringRefused,
)

GLES_FRAGMENT = """#version 300 es
#extension GL_OVR_multiview2 : require
precision highp float;
in vec2 uv;
layout(location = 0) out vec4 color;
void main() {
    color = vec4(uv, float(gl_ViewID_OVR), 1.0);
}
"""

GLES_VERTEX = """#version 300 es
#extension GL_OVR_multiview2 : require
layout(num_views = 2) in;
uniform mat4 views[2];
in vec4 pos;
out vec4 col;
void main() {
    col = vec4(float(gl_ViewID_OVR));
    gl_Position = views[gl_ViewID_OVR] * pos;
}
"""

GLES_VERTEX_WITHOUT_READ = """#version 300 es
#extension GL_OVR_multiview2 : require
layout(num_views = 4) in;
in vec4 pos;
void main() {
    gl_Position = pos;
}
"""

CROSSGL_VERTEX = """
shader Probe {
    struct VertexOutput {
        vec4 position @ gl_Position;
    }
    vertex {
        layout(num_views = %s) in;
        VertexOutput main() {
            VertexOutput output;
            output.position = vec4(float(gl_ViewIndex), 0.0, 0.0, 1.0);
            return output;
        }
    }
}
"""

OPENGL_VIEW_COUNT = (
    "#if !defined(GL_SPIRV) && !defined(VULKAN)\nlayout(num_views = 2) in;\n#endif\n"
)


def _translate(tmp_path, source, backend, suffix):
    path = tmp_path / f"probe{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend)


def _glslang(tmp_path, code, stage, *arguments):
    """Return glslang's log when it rejects ``code``, or ``""``."""
    if shutil.which("glslangValidator") is None:
        pytest.skip("glslangValidator is not installed")
    path = tmp_path / f"out.{stage}"
    path.write_text(code, encoding="utf-8")
    command = ["glslangValidator", *arguments, str(path)]
    if arguments:
        command[1:1] = ["-o", str(tmp_path / "out.spv")]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    return "" if result.returncode == 0 else result.stdout + result.stderr


@pytest.mark.parametrize(
    ("source", "suffix"),
    [(GLES_FRAGMENT, ".frag"), (GLES_VERTEX, ".vert")],
)
def test_gl_view_id_ovr_imports_as_the_crossgl_view_index(tmp_path, source, suffix):
    crossgl = _translate(tmp_path, source, "cgl", suffix)

    assert "gl_ViewID_OVR" not in crossgl
    assert "float(uint(gl_ViewIndex))" in crossgl


def test_imported_view_index_keeps_its_unsigned_type(tmp_path):
    crossgl = _translate(tmp_path, GLES_VERTEX, "cgl", ".vert")

    assert "views[uint(gl_ViewIndex)]" in crossgl
    assert "layout(num_views = 2) in;" in crossgl


@pytest.mark.parametrize(
    ("backend", "spelling"),
    [
        ("directx", "SV_ViewID"),
        ("metal", "[[amplification_id]]"),
        ("slang", "SV_ViewID"),
        ("vulkan", "BuiltIn ViewIndex"),
    ],
)
def test_imported_fragment_view_index_reaches_each_target(tmp_path, backend, spelling):
    code = _translate(tmp_path, GLES_FRAGMENT, backend, ".frag")

    assert "gl_ViewID_OVR" not in code
    assert spelling in code


@pytest.mark.parametrize("backend", ["directx", "metal"])
def test_imported_vertex_view_index_reaches_each_target(tmp_path, backend):
    code = _translate(tmp_path, GLES_VERTEX, backend, ".vert")

    assert "gl_ViewID_OVR" not in code
    assert ("SV_ViewID" if backend == "directx" else "[[amplification_id]]") in code


def test_fragment_round_trip_writes_one_extension_line(tmp_path):
    for backend in ("opengl", "webgl"):
        code = _translate(tmp_path, GLES_FRAGMENT, backend, ".frag")

        assert code.count("#extension GL_OVR_multiview2 : require") == 1
        assert _glslang(tmp_path, code, "frag") == ""


def test_opengl_vertex_states_its_view_count_outside_spirv(tmp_path):
    code = _translate(tmp_path, GLES_VERTEX, "opengl", ".vert")

    assert OPENGL_VIEW_COUNT in code
    assert "#define CROSSGL_VIEW_INDEX int(gl_ViewID_OVR)" in code
    assert "views[uint(CROSSGL_VIEW_INDEX)]" in code
    assert code.count("#extension GL_OVR_multiview2 : require") == 1
    # The source's default-block uniform becomes a uniform block without a binding, which SPIR-V GLSL rejects.
    assert _glslang(tmp_path, code, "vert") == ""


def test_webgl_vertex_reads_gl_view_id_ovr_with_its_view_count(tmp_path):
    code = _translate(tmp_path, GLES_VERTEX, "webgl", ".vert")

    assert code.startswith("#version 300 es\n#extension GL_OVR_multiview2 : require\n")
    assert code.count("#extension GL_OVR_multiview2 : require") == 1
    assert "layout(num_views = 2) in;\n" in code
    assert "gl_ViewIndex" not in code
    assert "views[uint(int(gl_ViewID_OVR))]" in code
    assert _glslang(tmp_path, code, "vert") == ""


@pytest.mark.parametrize("backend", ["opengl", "webgl"])
def test_view_count_is_kept_when_no_stage_reads_the_view_index(tmp_path, backend):
    code = _translate(tmp_path, GLES_VERTEX_WITHOUT_READ, backend, ".vert")

    assert "layout(num_views = 4) in;\n" in code
    assert code.count("#extension GL_OVR_multiview2 : require") == 1
    assert "CROSSGL_VIEW_INDEX" not in code
    assert _glslang(tmp_path, code, "vert") == ""
    if backend == "opengl":
        for arguments in (("-G",), ("-V",)):
            assert _glslang(tmp_path, code, "vert", *arguments) == ""


def test_crossgl_vertex_with_a_view_count_reads_the_view_index(tmp_path):
    code = _translate(tmp_path, CROSSGL_VERTEX % "2", "opengl", ".cgl")

    assert OPENGL_VIEW_COUNT in code
    assert "float(CROSSGL_VIEW_INDEX)" in code
    for arguments in ((), ("-G",), ("-V",)):
        assert _glslang(tmp_path, code, "vert", *arguments) == ""


@pytest.mark.parametrize(
    ("backend", "error"),
    [("opengl", OpenGLLoweringRefused), ("webgl", WebGLLoweringRefused)],
)
@pytest.mark.parametrize("count", ["0", "1.5"])
def test_a_view_count_that_is_not_a_positive_integer_is_refused(
    tmp_path, backend, error, count
):
    with pytest.raises(error, match="view count must be one integer constant"):
        _translate(tmp_path, CROSSGL_VERTEX % count, backend, ".cgl")
