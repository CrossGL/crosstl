"""Stage entry parameters that the host binds as blocks, and the ones GLSL cannot declare.

The Rust importer writes ``#[spirv(uniform)] params: &Params`` as the entry parameter ``uniform Params params
@set(0) @binding(3)`` and ``#[spirv(push_constant)] pc: &Constants`` as ``Constants pc @push_constant``. The GLSL
generator declared neither, so every read of ``params.x`` or ``pc.x`` named an undeclared identifier. Both are now
uniform blocks with an instance name: the first at its binding, the second the program's push-constant block. A
``@constant_id(n)`` entry parameter has no default value, which a GLSL specialization constant needs, so it is
refused instead of dropped. ``textureSize`` with a ``uint`` level converts it to the ``int`` GLSL declares.
"""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.refusals import OpenGLRefusal

GLSLANG = shutil.which("glslangValidator")


def translate(tmp_path, source, backend="opengl"):
    path = tmp_path / "shader.cgl"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend)


def assert_compiles(code, *extra):
    if GLSLANG is None:
        return
    result = subprocess.run(
        [GLSLANG, "--stdin", "-S", "comp", *extra],
        input=code,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


UNIFORM_STRUCT_PARAMETER = """
shader main {
    struct Params {
        int n0;
        int n1;
    }
    compute probe {
        void main(uvec3 id @ gl_GlobalInvocationID,
                  RWStructuredBuffer<float> outp @ set(0) @ binding(1),
                  uniform Params params @ set(0) @ binding(3)) @numthreads(1, 1, 1) {
            uint i = id.x;
            outp[i] = float(params.n0 + params.n1);
        }
    }
}
"""

PUSH_CONSTANT_PARAMETER = """
shader main {
    struct Constants {
        float a;
        int b;
    }
    compute probe {
        void main(uvec3 id @ gl_GlobalInvocationID,
                  RWStructuredBuffer<float> outp @ set(0) @ binding(1),
                  Constants pc @ push_constant) @numthreads(1, 1, 1) {
            uint i = id.x;
            outp[i] = pc.a * float(pc.b);
        }
    }
}
"""

SPECIALIZATION_CONSTANT_PARAMETER = """
shader main {
    compute probe {
        void main(uvec3 id @ gl_GlobalInvocationID,
                  RWStructuredBuffer<float> outp @ set(0) @ binding(1),
                  uint scale @ constant_id(0)) @numthreads(1, 1, 1) {
            uint i = id.x;
            outp[i] = float(scale);
        }
    }
}
"""

TEXTURE_SIZE_UINT_LEVEL = """
shader main {
    sampler2D u0 @binding(8);
    compute probe {
        void main(uvec3 id @ gl_GlobalInvocationID,
                  RWStructuredBuffer<uint> uin @ set(0) @ binding(0),
                  RWStructuredBuffer<uvec2> outp @ set(0) @ binding(1)) @numthreads(1, 1, 1) {
            uint i = id.x;
            uint level = uin[i];
            uvec2 r = textureSize(u0, level);
            outp[i] = r;
        }
    }
}
"""


@pytest.mark.parametrize("backend", ["opengl", "gles"])
def test_uniform_structure_parameter_is_a_bound_block(tmp_path, backend):
    code = translate(tmp_path, UNIFORM_STRUCT_PARAMETER, backend)
    block = code[code.index("uniform Params") :]
    assert "binding = 3) uniform Params" in code
    assert block.index("params;") < block.index("void main")
    assert "float((params.n0 + params.n1))" in code
    assert_compiles(code)


def test_push_constant_structure_parameter_is_the_push_constant_block(tmp_path):
    code = translate(tmp_path, PUSH_CONSTANT_PARAMETER)
    vulkan = code[code.index("#ifdef VULKAN") : code.index("#else")]
    assert "layout(push_constant) uniform Constants" in vulkan
    assert "pc;" in vulkan
    assert "(pc.a * float(pc.b))" in code
    assert_compiles(code)
    assert_compiles(code, "-V", "-o", "/dev/null")


def test_specialization_constant_parameter_is_refused(tmp_path):
    with pytest.raises(OpenGLRefusal, match="specialization constant 'scale'"):
        translate(tmp_path, SPECIALIZATION_CONSTANT_PARAMETER)


def test_texture_size_converts_an_unsigned_level(tmp_path):
    code = translate(tmp_path, TEXTURE_SIZE_UINT_LEVEL)
    assert "textureSize(u0, int(level))" in code
    assert_compiles(code)
