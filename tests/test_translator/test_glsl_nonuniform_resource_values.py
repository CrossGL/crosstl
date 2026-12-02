"""GLSL output of texture operations on a resource value marked ``nonuniformEXT``.

The SPIR-V importer marks every value SPIR-V decorates ``NonUniform`` with ``nonuniformEXT``: glslang decorates both
the descriptor index and the sampler loaded through it, so ``textureLod(tex[nonuniformEXT(k)], ...)`` imports as
``textureLod(nonuniformEXT(tex[nonuniformEXT(k)]), ...)``. GL_EXT_nonuniform_qualifier accepts ``nonuniformEXT`` on
any expression, so the texture operation's resource is the one its operand names; the generator refused it because
it did not see through the marker.
"""

import shutil
import subprocess

import pytest

import crosstl

GLSLANG = shutil.which("glslangValidator")

NONUNIFORM_SAMPLER_VALUE = """shader main {
    struct B0 {
        float fin[];
    };
    RWStructuredBuffer<B0> inputs @set(0) @binding(0);
    struct B1 {
        float outp[];
    };
    RWStructuredBuffer<B1> outputs @set(0) @binding(1);
    sampler2D tex[2] @set(0) @binding(3);
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        uint3 gl_GlobalInvocationID @input @gl_GlobalInvocationID;
        void main() {
            uint i = gl_GlobalInvocationID[0];
            int k = (int(inputs[0].fin[i]) & 1);
            vec2 uv = float2(inputs[0].fin[i], 0.5);
            float lod = textureLod(nonuniformEXT(tex[nonuniformEXT(k)]), uv, 0.0)[0];
            float sampled = texture(nonuniformEXT(tex[k]), uv)[1];
            ivec2 size = textureSize(nonuniformEXT(tex[nonuniformEXT(k)]), 0);
            outputs[0].outp[i] = lod + sampled + float(size.x);
        }
    }
}
"""


def _translate(tmp_path, source, backend):
    path = tmp_path / "nonuniform.cgl"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend)


def _glslang(tmp_path, name, code):
    path = tmp_path / name
    path.write_text(code, encoding="utf-8")
    result = subprocess.run(
        [GLSLANG, "-V", str(path), "-o", str(tmp_path / f"{name}.spv")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    ("backend", "version"),
    [("opengl", "#version 430 core"), ("gles", "#version 320 es")],
)
def test_texture_operations_read_through_a_nonuniform_resource_value(
    tmp_path, backend, version
):
    code = _translate(tmp_path, NONUNIFORM_SAMPLER_VALUE, backend)

    assert code.startswith(version)
    assert "#extension GL_EXT_nonuniform_qualifier : require" in code
    assert "textureLod(nonuniformEXT(tex[nonuniformEXT(k)]), uv, 0.0)" in code
    assert "texture(nonuniformEXT(tex[k]), uv)" in code
    assert "textureSize(nonuniformEXT(tex[nonuniformEXT(k)]), 0)" in code
    if GLSLANG:
        _glslang(tmp_path, "nonuniform.comp", code)
