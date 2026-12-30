"""Row-major struct members are stored as their column-major transpose where structs cannot carry the layout."""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.semantics import RowMajorMemberError
from tests.kernel_value_helpers import kernel_values

STRUCT = """shader P {
    struct S {
        mat3x2 a;
        @ row_major
        mat3x2 b;
        @ row_major
        mat2 c[2];
    }
    buffer S* sb;
    buffer float* outp;
    S make(mat3x2 m) {
        return S(m, m, {mat2(1.0), mat2(2.0)});
    }
    compute {
    @ numthreads(1, 1, 1)
    void main(uvec3 id @ gl_GlobalInvocationID) {
        S s = sb[0];
        uint i = id.x;
        mat3x2 whole = s.b;
        vec2 column = s.b[2];
        float element = s.b[1][0];
        float picked = s.b[i][1];
        float listed = s.c[1][0][1];
        vec2 product = s.b * vec3(1.0, 2.0, 3.0);
        sb[0].b = whole;
        sb[0].b[2][1] = element;
        sb[0].b += whole;
        sb[0].c[0][1][0] = listed;
        S t = {whole, whole, {mat2(1.0), mat2(3.0)}};
        S u = make(whole);
        outp[i] = column.x + picked + product.y + t.b[0][1] + u.c[1][0][0];
    }
    }
}
"""


def _translate(tmp_path, source, backend):
    path = tmp_path / "shader.cgl"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _flat(code):
    return " ".join(code.split())


def test_glsl_declares_the_transpose_and_rewrites_every_use(tmp_path):
    code = _flat(_translate(tmp_path, STRUCT, "opengl"))
    assert re.search(r"struct S \{ mat3x2 a; mat2x3 b; mat2 c\[2\]; \};", code)
    assert "row_major" not in code
    assert "mat3x2 whole = transpose(s.b);" in code
    assert "vec2 column = transpose(s.b)[2];" in code
    assert "float element = s.b[0][1];" in code
    assert "float picked = s.b[1][i];" in code
    assert "float listed = s.c[1][1][0];" in code
    assert "transpose(s.b) * vec3(1.0, 2.0, 3.0)" in code
    assert "sb[0].b = transpose(whole);" in code
    assert "sb[0].b[1][2] = element;" in code
    assert "sb[0].b = transpose((transpose(sb[0].b) + whole));" in code
    assert "sb[0].c[0][0][1] = listed;" in code
    assert (
        "return S(m, transpose(m), mat2[2](transpose(mat2(1.0)), transpose(mat2(2.0))));"
        in code
    )
    assert (
        "S t = S(whole, transpose(whole), mat2[2](transpose(mat2(1.0)), transpose(mat2(3.0))));"
        in code
    )
    assert "t.b[1][0]" in code


def test_metal_declares_the_transpose(tmp_path):
    code = _flat(_translate(tmp_path, STRUCT, "metal"))
    assert "float2x3 b;" in code
    assert "row_major" not in code
    assert "float element = s.b[0][1];" in code
    assert "transpose(s.b)[2]" in code


@pytest.mark.parametrize("backend", ["vulkan", "wgsl"])
def test_spirv_and_wgsl_declare_the_transpose(tmp_path, backend):
    code = _translate(tmp_path, STRUCT, backend)
    assert "RowMajor" not in code
    assert "row_major" not in code
    assert "Transpose" in code if backend == "vulkan" else "transpose(" in code


VALUES = """shader P {
    struct S { mat2x3 a; @row_major mat3x2 b; @row_major mat2 c[2]; };
    RWStructuredBuffer<S> sb @binding(1);
    RWStructuredBuffer<float> o @binding(2);
    compute {
        layout(local_size_x = 1) in;
        void main() {
            uint i = uint(o[7]);
            S s = sb[0];
            mat3x2 whole = s.b;
            vec2 column = sb[1].b[2];
            o[0] = whole[2][1];
            o[1] = column.y;
            o[2] = sb[1].b[i + 1][i];
            o[3] = sb[1].c[1][1][0];
            o[4] = s.a[1][2];
            vec2 product = s.b * vec3(1.0, 2.0, 3.0);
            o[5] = product.x;
            o[6] = product.y;
            sb[0].b = whole + whole;
            sb[0].b[2][1] = 7.0;
            sb[1].b[i + 1] = vec2(8.0, 9.0);
            sb[1].c[0][0][1] = 5.0;
            sb[1].b[0] += column;
        }
    }
}
"""


@pytest.mark.parametrize("target", ["directx", "slang", "vulkan", "opengl", "wgsl"])
def test_a_row_major_member_whose_rows_std430_pads(tmp_path, target):
    # std430 stores the row-major mat3x2 'b' as two vec3 rows 16 bytes apart (32 bytes); an HLSL structured
    # buffer packs 'row_major float2x3' into 24, so HLSL output holds the buffer as words.
    before = [float(value) for value in range(1, 49)]
    after = list(before)
    for index, value in {
        **{8: 18.0, 9: 20.0, 10: 22.0, 12: 26.0, 13: 28.0, 14: 7.0},
        **{32: 68.0, 33: 8.0, 36: 76.0, 37: 9.0, 42: 5.0},
    }.items():
        after[index] = value
    assert kernel_values(
        tmp_path,
        VALUES,
        target,
        [("f", before), ("f", [0.0] * 8)],
        1,
        suffix=".cgl",
        dx_layout=target == "directx",
    ) == [after, [15.0, 39.0, 34.0, 46.0, 7.0, 62.0, 86.0, 0.0]]


def test_hlsl_keeps_row_major_struct_members_with_the_same_layout(tmp_path):
    source = STRUCT.replace(
        "        @ row_major\n        mat3x2 b;",
        "        @ row_major\n        mat2x3 b;",
    )
    source = source.replace("mat3x2 whole = s.b;", "mat2x3 whole = s.b;")
    source = source.replace("vec2 column = s.b[2];", "vec3 column = s.b[1];")
    source = source.replace("float picked = s.b[i][1];", "float picked = s.b[1][i];")
    source = source.replace("s.b * vec3(1.0, 2.0, 3.0)", "s.b * vec2(1.0, 2.0)")
    source = source.replace("vec2 product", "vec3 product")
    source = source.replace("sb[0].b[2][1] = element;", "sb[0].b[1][2] = element;")
    source = source.replace("S t = {whole, whole,", "S t = {mat3x2(1.0), whole,")
    source = source.replace("S u = make(whole);", "S u = make(mat3x2(1.0));")
    source = source.replace("return S(m, m,", "return S(m, mat2x3(1.0),")
    code = _flat(_translate(tmp_path, source, "directx"))
    # Three vec2 rows: 8-byte aligned under std430 and packed the same in an HLSL structured buffer.
    assert "row_major float3x2 b;" in code
    assert "RWStructuredBuffer<S> sb" in code


BLOCK = """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer B { layout(row_major) mat3x2 m; float o[]; } b;
void main() { b.o[0] = b.m[2][1] + b.m[0][1]; }
"""


@pytest.mark.parametrize("backend", ["opengl", "metal", "directx", "slang"])
def test_glsl_buffer_block_members_are_transposed_everywhere(tmp_path, backend):
    path = tmp_path / "block.comp"
    path.write_text(BLOCK)
    code = _flat(crosstl.translate(str(path), backend=backend, format_output=False))
    if backend == "opengl":
        assert "mat2x3 m;" in code
        assert "b.m[1][2] + b.m[1][0]" in code
    if backend == "metal":
        # The row-major mat3x2 takes two 16-byte rows, so `o` starts at byte 32.
        assert "(b + 32)" in code
    if backend == "directx":
        assert "Load3" in code and "(32)" not in code.replace(" ", "")
    if backend == "slang":
        # Slang moves three words through a helper (slang_byte_address_words).
        flat = code.replace(" ", "")
        assert (
            "__crossgl_load3_uint(b,0)" in flat and "__crossgl_load3_uint(b,16)" in flat
        )
        assert "(32)" not in flat and ",32)" not in flat
    if backend in ("directx", "slang"):
        assert "row_major" not in code


def test_locals_of_a_switch_case_stay_in_a_block(tmp_path):
    source = _with_statement(
        "switch (i) { case 0u: sb[0].b[1] = vec2(1.0); break; default: sb[0].b[2]++; }"
    )
    code = _flat(_translate(tmp_path, source, "metal"))
    assert "{ float2 row_major_value_0 = float2(1.0" in code


def test_untouched_without_row_major_members(tmp_path):
    source = STRUCT.replace("        @ row_major\n", "")
    code = _flat(_translate(tmp_path, source, "opengl"))
    assert "transpose(" not in code
    assert "mat3x2 b;" in code


HELPERS = """    void bump(inout mat3x2 m) { m = m * 2.0; }
    void bumpc(inout vec2 v) { v = v * 2.0; }
    float taken(inout vec2 v) { v = v.yx; return v.x; }
    compute {
"""


def _with_statement(statement):
    return STRUCT.replace("    compute {\n", HELPERS).replace(
        "        S u = make(whole);\n",
        f"        S u = make(whole);\n        {statement}\n",
    )


@pytest.mark.parametrize(
    "statement, expected",
    [
        (
            "sb[0].b[1] = vec2(1.0, 2.0);",
            "vec2 row_major_value_0 = vec2(1.0, 2.0); "
            "sb[0].b[0][1] = row_major_value_0.x; sb[0].b[1][1] = row_major_value_0.y;",
        ),
        ("sb[0].b[1].y = 1.0;", "sb[0].b[1][1] = row_major_value_0;"),
        (
            "sb[0].b[i].yx = vec2(1.0, 2.0);",
            "sb[0].b[1][row_major_index_0] = row_major_value_0.x; "
            "sb[0].b[0][row_major_index_0] = row_major_value_0.y;",
        ),
        (
            "sb[0].b[2] *= 3.0;",
            "vec2 row_major_value_0 = (transpose(sb[0].b)[2] * 3.0); sb[0].b[0][2] = row_major_value_0.x;",
        ),
        ("sb[0].b[1]++;", "(sb[0].b[0][1]++); (sb[0].b[1][1]++);"),
        (
            "bump(sb[0].b);",
            "mat3x2 row_major_value_0 = transpose(sb[0].b); bump(row_major_value_0); "
            "sb[0].b = transpose(row_major_value_0);",
        ),
        (
            "float back = taken(sb[0].b[1]);",
            "vec2 row_major_value_0 = transpose(sb[0].b)[1]; float back = taken(row_major_value_0); "
            "sb[0].b[0][1] = row_major_value_0.x; sb[0].b[1][1] = row_major_value_0.y;",
        ),
        (
            "if (i > 2u) bumpc(sb[0].c[1][0]);",
            "bumpc(row_major_value_0); sb[0].c[1][0][0] = row_major_value_0.x; "
            "sb[0].c[1][1][0] = row_major_value_0.y; }",
        ),
        (
            "sb[i++].b += mat3x2(1.0);",
            "uint row_major_index_0 = (i++); "
            "sb[row_major_index_0].b = transpose((transpose(sb[row_major_index_0].b) + mat3x2(1.0)));",
        ),
        (
            "sb[i++].b[i++] = vec2(1.0);",
            "sb[row_major_index_0].b[0][row_major_index_1] = row_major_value_0.x;",
        ),
    ],
)
def test_writes_take_one_store_for_each_component(tmp_path, statement, expected):
    code = _flat(_translate(tmp_path, _with_statement(statement), "opengl"))
    assert expected in code


@pytest.mark.parametrize(
    "statement, message",
    [
        ("vec2 v = sb[0].b[1] = vec2(1.0);", "an assignment of a column"),
        (
            "for (int k = 0; k < 2; sb[0].b[k++]++) { }",
            "an increment or decrement of a column",
        ),
        (
            "float v = 1.0 + taken(sb[0].b[1]);",
            "passing to an out or inout parameter of a column",
        ),
        ("sb[i].b[i++][0] = 1.0;", "through indices with side effects"),
    ],
)
def test_refuses_uses_the_transposed_storage_cannot_keep(tmp_path, statement, message):
    with pytest.raises(RowMajorMemberError, match=re.escape(message)):
        _translate(tmp_path, _with_statement(statement), "opengl")


def test_an_array_of_two_transposed_members_is_copied_whole(tmp_path):
    source = STRUCT.replace(
        "S s = sb[0];", "S s = sb[0]; sb[0].c = sb[1].c; mat2 local[2] = sb[1].c;"
    )
    code = _flat(_translate(tmp_path, source, "opengl"))
    assert "sb[0].c = sb[1].c;" in code
    assert "local[2] = mat2[2](transpose(sb[1].c[0]), transpose(sb[1].c[1]));" in code


@pytest.mark.skipif(
    shutil.which("glslangValidator") is None, reason="glslangValidator unavailable"
)
def test_glsl_output_compiles(tmp_path):
    output = tmp_path / "out.comp"
    output.write_text(_translate(tmp_path, STRUCT, "opengl"))
    result = subprocess.run(
        ["glslangValidator", "-S", "comp", str(output)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
