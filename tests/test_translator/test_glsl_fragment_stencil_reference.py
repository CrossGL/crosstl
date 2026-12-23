"""The fragment stencil reference output written by name.

CrossGL names the stencil reference output ``gl_FragStencilRefEXT`` (``gl_FragStencilRefARB`` is its alias). GLSL
declares it only through GL_ARB_shader_stencil_export, as ``out int gl_FragStencilRefARB``, and OpenGL ES and
WebGL 2 have no stencil export at all. A program that writes it by name, rather than through a member with the
semantic, must still get the ARB spelling and the ``#extension`` on desktop GLSL and a refusal on GLSL ES.
"""

from __future__ import annotations

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.glsl_refusals import (
    OpenGLLoweringRefused,
    WebGLLoweringRefused,
)

GLSLANG = shutil.which("glslangValidator")
needs_glslang = pytest.mark.skipif(
    GLSLANG is None, reason="glslangValidator is not installed"
)

EXTENSION = "#extension GL_ARB_shader_stencil_export : require"

BY_EXT_NAME = """shader S {
    fragment {
        vec4 main() @ gl_FragColor {
            gl_FragStencilRefEXT = 3;
            return vec4(1.0);
        }
    }
}
"""

BY_ARB_NAME = BY_EXT_NAME.replace("gl_FragStencilRefEXT", "gl_FragStencilRefARB")

UNSIGNED_BY_NAME = """shader S {
    fragment {
        vec4 main() @ gl_FragColor {
            uint reference = 3u;
            gl_FragStencilRefEXT = reference;
            return vec4(1.0);
        }
    }
}
"""

BY_SEMANTIC = """shader S {
    fragment {
        struct Out {
            vec4 color @ gl_FragColor;
            int stencil @ gl_FragStencilRefEXT;
        };
        Out main() {
            Out result;
            result.color = vec4(1.0);
            result.stencil = 3;
            return result;
        }
    }
}
"""


def _translate(tmp_path, source, backend):
    path = tmp_path / "stencil.cgl"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend)


def _glslang(tmp_path, code):
    path = tmp_path / "stencil.frag"
    path.write_text(code, encoding="utf-8")
    return subprocess.run(
        [GLSLANG, str(path)], capture_output=True, text=True, check=False
    )


@pytest.mark.parametrize(
    "source",
    [BY_EXT_NAME, BY_ARB_NAME, BY_SEMANTIC],
    ids=["ext-name", "arb-name", "semantic"],
)
def test_desktop_glsl_writes_the_arb_output_under_its_extension(tmp_path, source):
    code = _translate(tmp_path, source, "opengl")

    assert "gl_FragStencilRefARB = 3;" in code
    assert "gl_FragStencilRefEXT" not in code
    assert code.count(EXTENSION) == 1
    assert code.index(EXTENSION) < code.index("void main()")


def test_desktop_glsl_converts_an_unsigned_reference_written_by_name(tmp_path):
    code = _translate(tmp_path, UNSIGNED_BY_NAME, "opengl")

    assert "gl_FragStencilRefARB = int(reference);" in code
    assert EXTENSION in code


@needs_glslang
@pytest.mark.parametrize(
    "source",
    [BY_EXT_NAME, BY_ARB_NAME, UNSIGNED_BY_NAME, BY_SEMANTIC],
    ids=["ext-name", "arb-name", "unsigned", "semantic"],
)
def test_desktop_glsl_stencil_reference_compiles(tmp_path, source):
    result = _glslang(tmp_path, _translate(tmp_path, source, "opengl"))

    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    ("backend", "error"),
    [("gles", OpenGLLoweringRefused), ("webgl", WebGLLoweringRefused)],
)
@pytest.mark.parametrize(
    "source",
    [BY_EXT_NAME, BY_ARB_NAME, BY_SEMANTIC],
    ids=["ext-name", "arb-name", "semantic"],
)
def test_glsl_es_refuses_the_stencil_reference(tmp_path, source, backend, error):
    with pytest.raises(error, match="no stencil reference output"):
        _translate(tmp_path, source, backend)
