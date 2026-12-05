"""GLSL output declares an untyped shader-scope ``let`` with its initializer's type (issue #3580).

See :mod:`crosstl.translator.codegen.glsl_untyped_globals`.
"""

from __future__ import annotations

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.glsl_refusals import OpenGLLoweringRefused

VECTOR = """shader P {
    let v = vec3(1.0, 2.0, 3.0);
    let scale = 2.0;
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* outp;
        void main() { outp[0] = v.y * scale; }
    }
}
"""

# Each initializer may read the globals declared before it.
CHAIN = """shader P {
    ivec2 base = ivec2(1, 2);
    let a = base * 3;
    let b = a.y + 1;
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* outp;
        void main() { outp[0] = float(b + a.x); }
    }
}
"""

UNRESOLVED = """shader P {
    let scale = missing_symbol;
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* outp;
        void main() { outp[0] = scale; }
    }
}
"""


def _translate(tmp_path, source, backend="opengl"):
    path = tmp_path / "probe.cgl"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _validate(tmp_path, glsl):
    if shutil.which("glslangValidator") is None:
        return
    path = tmp_path / "probe.comp"
    path.write_text(glsl)
    result = subprocess.run(
        ["glslangValidator", "-S", "comp", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_untyped_globals_take_their_initializer_types(tmp_path):
    glsl = _translate(tmp_path, VECTOR)
    assert "uniform vec3 v = vec3(1.0, 2.0, 3.0);" in glsl
    assert "uniform float scale = 2.0;" in glsl
    _validate(tmp_path, glsl)


def test_an_initializer_reads_earlier_globals(tmp_path):
    glsl = _translate(tmp_path, CHAIN)
    assert "ivec2 a;" in glsl
    assert "int b;" in glsl
    assert "float b" not in glsl
    _validate(tmp_path, glsl)


def test_an_untyped_global_without_an_inferable_type_is_refused(tmp_path):
    with pytest.raises(OpenGLLoweringRefused, match="type of 'scale' is not written"):
        _translate(tmp_path, UNRESOLVED)
