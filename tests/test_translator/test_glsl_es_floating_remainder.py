"""GLSL ES and WebGL output of the exact floating remainder (``fmod``) helper.

The binary32 helper uses only ``floatBitsToUint``, ``uintBitsToFloat`` and 32-bit unsigned arithmetic, which GLSL ES
3.00 declares (section 8.3), so GLSL ES and WebGL 2 output writes it as desktop GLSL does. The binary64 helper needs
``double``, which no GLSL ES version has, so it stays refused with a typed diagnostic.
"""

import shutil
import subprocess

import pytest

from crosstl.translator import parse
from crosstl.translator.codegen.GLSL_codegen import (
    GLSLCodeGen,
    OpenGLFloatingRemainderError,
)
from crosstl.translator.codegen.webgl_codegen import WebGLCodeGen

GRAPHICS = """
shader Remainder {
    vertex {
        vec4 main(vec3 position @ POSITION) @ gl_Position {
            return vec4(position, 1.0);
        }
    }
    fragment {
        uniform float divisor;
        uniform vec2 values;
        vec4 main() @ gl_FragColor {
            vec2 pair = fmod(values, divisor);
            return vec4(pair, fmod(divisor, values.x), 1.0);
        }
    }
}
"""

COMPUTE = """
shader Remainder {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* values;
        void main() {
            values[0] = fmod(values[1], values[2]);
            vec3 triple = fmod(vec3(values[3], values[4], values[5]), values[6]);
            values[7] = triple.y;
        }
    }
}
"""

DOUBLE_COMPUTE = """
shader Remainder {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer double* values;
        void main() {
            values[0] = fmod(values[1], values[2]);
        }
    }
}
"""


def _validate(tmp_path, code, stage):
    if shutil.which("glslangValidator") is None:
        return
    path = tmp_path / f"remainder.{stage}"
    path.write_text(code)
    result = subprocess.run(
        ["glslangValidator", "-S", stage, str(path)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("backend", ["gles", "webgl"])
def test_es_graphics_output_writes_the_binary32_remainder_helper(tmp_path, backend):
    generator = (
        WebGLCodeGen() if backend == "webgl" else GLSLCodeGen(target_profile="gles")
    )
    code = generator.generate(parse(GRAPHICS))
    assert code.startswith("#version 300 es\n")
    assert "float crossgl_fmod_float(float left, float right)" in code
    assert "vec2 crossgl_fmod_vec2(vec2 left, vec2 right)" in code
    assert "floatBitsToUint(left)" in code
    assert "fmod(" not in code.replace("crossgl_fmod_", "")
    for stage in ("vert", "frag"):
        _validate(tmp_path, code, stage)


def test_es_compute_output_writes_the_binary32_remainder_helper(tmp_path):
    code = GLSLCodeGen(target_profile="gles").generate(parse(COMPUTE))
    assert code.startswith("#version 310 es\n")
    assert "values[0] = crossgl_fmod_float(values[1], values[2]);" in code
    assert "vec3 crossgl_fmod_vec3(vec3 left, vec3 right)" in code
    _validate(tmp_path, code, "comp")


def test_desktop_output_keeps_the_binary32_remainder_helper(tmp_path):
    code = GLSLCodeGen().generate(parse(COMPUTE))
    assert "float crossgl_fmod_float(float left, float right)" in code
    _validate(tmp_path, code, "comp")


def test_es_output_refuses_the_binary64_remainder():
    with pytest.raises(OpenGLFloatingRemainderError) as caught:
        GLSLCodeGen(target_profile="gles").generate(parse(DOUBLE_COMPUTE))
    assert caught.value.reason in {"unsupported-profile", "unsupported-operand-type"}
    assert (
        caught.value.project_diagnostic_code
        == "project.translate.opengl-fmod-unrepresentable"
    )
