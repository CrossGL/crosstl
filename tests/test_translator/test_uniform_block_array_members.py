"""Members of an array of GLSL uniform blocks: row-major matrices, explicit offsets, and the columns read from them."""

import re

import pytest

import crosstl
from crosstl.translator.semantics.member_placements import (
    ConstantBufferArrayLayoutError,
)
from crosstl.translator.semantics.row_major_struct_members import (
    RowMajorStructMemberUnsupportedError,
)
from tools.coverage import validators

LANGUAGES = {"opengl": "glsl", "directx": "hlsl", "vulkan": "spirv", "slang": "slang"}
HEADER = """#version 450
layout(local_size_x=1) in;
layout(std430,binding=2) buffer O{ vec4 o[]; };
"""
MATRICES = HEADER + """
layout(std140,binding=0) uniform U{ layout(row_major) mat3x2 m; layout(row_major) mat4 s; vec4 z; } u[2];
layout(std430,binding=3) buffer S{ mat3x2 m; } b;
void main(){ int j=int(gl_GlobalInvocationID.x)&1;
  o[0]=vec4(u[1].m[1],u[0].m[2]); o[1]=u[1].s*u[j].z; o[2]=vec4(u[1].s[3][j]); }
"""
STRUCTURES = HEADER + """
struct L{ mat4 m; };
layout(std140,binding=0) uniform U{ layout(row_major) L l; L p; } u[2];
void main(){ o[0]=u[1].l.m[1]+u[1].p.m[2]; }
"""
OFFSETS = HEADER + """
layout(std140,binding=0) uniform U{
  layout(offset=16) vec4 a; layout(offset=64) mat3 m; layout(align=32) float f[3]; float k; } u[2];
void main(){ o[0]=u[1].a+vec4(u[0].m[1],u[1].f[2])*u[0].k; }
"""


def _translate(tmp_path, source, target):
    path = tmp_path / "shader.comp"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


def _validated(tmp_path, source, target):
    code = _translate(tmp_path, source, target)
    language = LANGUAGES[target]
    if validators.available(language):
        outcome = validators.validate(language, code, "compute")
        assert outcome.accepted, f"{outcome.log}\n{code}"
    return code


@pytest.mark.parametrize("target", sorted(LANGUAGES))
def test_row_major_matrices_of_a_block_array_compile(tmp_path, target):
    _validated(tmp_path, MATRICES, target)


def test_glsl_reads_a_row_major_matrix_of_a_block_array_through_its_transpose(tmp_path):
    code = _translate(tmp_path, MATRICES, "opengl")

    assert "mat2x3 m;" in code
    assert "vec4(transpose(u[1].m)[1], transpose(u[0].m)[2])" in code
    assert "transpose(u[1].s) * u[j].z" in code
    assert "u[1].s[j][3]" in code


@pytest.mark.parametrize("target", ["directx", "slang"])
def test_hlsl_reads_a_column_when_another_struct_has_a_member_of_that_name(
    tmp_path, target
):
    code = _translate(tmp_path, MATRICES, target)

    assert "u[1].m._m01_m11" in code


@pytest.mark.parametrize("target", sorted(LANGUAGES))
def test_row_major_structures_of_a_block_array_compile(tmp_path, target):
    _validated(tmp_path, STRUCTURES, target)


def test_a_row_major_structure_of_a_block_array_keeps_its_order(tmp_path):
    glsl = _translate(tmp_path, STRUCTURES, "opengl")
    hlsl = _translate(tmp_path, STRUCTURES, "directx")

    assert "layout(row_major) L l;" in glsl
    assert re.search(r"struct L_row_major \{\s*row_major float4x4 m;", hlsl)


def test_reading_a_whole_row_major_structure_of_a_block_array_is_refused(tmp_path):
    source = STRUCTURES.replace("o[0]=", "L c=u[1].l; o[0]=c.m[0]+")

    with pytest.raises(RowMajorStructMemberUnsupportedError, match="'l' of 'U'"):
        _translate(tmp_path, source, "directx")


def test_glsl_states_the_offsets_of_a_block_array(tmp_path):
    code = _validated(tmp_path, OFFSETS, "opengl")

    assert re.findall(r"layout\(offset = (\d+)\)", code) == ["16", "64", "128", "176"]


def test_webgl_refuses_the_offsets_of_a_block_array(tmp_path):
    with pytest.raises(ConstantBufferArrayLayoutError, match="'u'"):
        _translate(tmp_path, OFFSETS, "webgl")
