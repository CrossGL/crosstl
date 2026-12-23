"""GLSL output refuses a uniform block whose structure holds an opaque type.

GLSL interface blocks, uniform blocks included, cannot hold samplers, textures, images or atomic counters (GLSL
4.60 and GLSL ES 3.20 section 4.3.9). A CrossGL ``constant Slot& slot`` entry parameter, as Metal's ``constant
Slot& slot [[buffer(2)]]`` with a texture member imports, became ``uniform Slot { sampler2D tex; float scale; }``,
which glslang rejects. The generator refuses it with a typed diagnostic; a uniform structure of plain values still
translates.
"""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic

SOURCE = """
shader main {{
    struct Inner {{
        {inner}
    }}
    struct Slot {{
        {member}
        float scale;
    }}
    compute {{
        @ stage_entry
        void probe(RWStructuredBuffer<float> outp @buffer(1), uvec3 id @gl_GlobalInvocationID,
                   constant Slot& slot @buffer(2)) {{
            uint i = id.x;
            buffer_store(outp, i, {value} * slot.scale);
        }}
    }}
}}
"""

OPAQUE = SOURCE.format(
    inner="float unused;",
    member="texture2D tex; sampler smp;",
    value="textureLod(slot.tex, slot.smp, vec2(0.5, 0.5), 0.0).x",
)
NESTED_OPAQUE = SOURCE.format(
    inner="texture2D tex;", member="Inner inner;", value="1.0"
)
PLAIN = SOURCE.format(inner="float unused;", member="vec4 tint;", value="slot.tint.x")

GLSL_TARGETS = ["opengl", "gles"]


def _translate(tmp_path, source, target):
    path = tmp_path / "shader.cgl"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", GLSL_TARGETS)
def test_uniform_block_with_a_texture_member_is_refused(tmp_path, target):
    with pytest.raises(TranslationDiagnostic) as raised:
        _translate(tmp_path, OPAQUE, target)
    message = str(raised.value)
    assert "project.translate.opengl-lowering-unsupported" in message
    assert "uniform block 'slot'" in message
    assert "member 'tex'" in message
    assert "section 4.3.9" in message


@pytest.mark.parametrize("target", GLSL_TARGETS)
def test_uniform_block_with_a_nested_opaque_member_is_refused(tmp_path, target):
    with pytest.raises(TranslationDiagnostic) as raised:
        _translate(tmp_path, NESTED_OPAQUE, target)
    assert "member 'inner.tex'" in str(raised.value)


@pytest.mark.parametrize("target", GLSL_TARGETS)
def test_uniform_block_of_plain_values_still_translates(tmp_path, target):
    code = _translate(tmp_path, PLAIN, target)
    assert "uniform Slot" in code
    assert "vec4 tint;" in code
    if shutil.which("glslangValidator") is None:
        pytest.skip("glslangValidator is not on PATH")
    shader = tmp_path / "out.comp"
    shader.write_text(code, encoding="utf-8")
    result = subprocess.run(
        ["glslangValidator", str(shader)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
