"""Row-major matrices in SPIR-V storage blocks, written as HLSL and Slang byte-address buffers.

SPIR-V decorates a row-major matrix member ``RowMajor`` with a ``MatrixStride`` (SPIR-V 1.6, section 2.16.2), and the
SPIR-V importer keeps it as ``mat2 m @row_major`` in the block's struct. It declares the block as a one-element
``RWStructuredBuffer<Block>``, which :mod:`crosstl.translator.semantics.storage_blocks` later rewrites into a GLSL
buffer block. HLSL and Slang output hold a buffer block as a byte-address buffer whose loads and stores read every
matrix by columns, so :mod:`crosstl.translator.semantics.row_major_members` stores the row-major members of buffer
block structs transposed for them. It ran before the rewrite and missed these blocks, so a row-major ``mat2`` was
written column by column and ``m[0][1]`` went to byte 4 instead of byte 8 (row 1, column 0).
"""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl

# The CrossGL the SPIR-V importer writes for a std430 block holding a runtime array of structs with a row-major
# mat2 (GLSL ``layout(std430) buffer B1 { layout(row_major) Rows outp[]; }``).
IMPORTED_ROWS = """shader main {
    struct Rows {
        mat2 m @row_major;
        float2 w;
    }
    struct B1 {
        Rows outp[];
    };
    RWStructuredBuffer<B1> outp_block @set(0) @binding(1);
    struct B0 {
        float fin[];
    };
    RWStructuredBuffer<B0> in_block @set(0) @binding(0);
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        uint3 gl_GlobalInvocationID @input @gl_GlobalInvocationID;
        void main() {
            uint i;
            mat2 c;
            i = gl_GlobalInvocationID[0];
            outp_block[0].outp[i].m = mat2(float2(in_block[0].fin[i], 1.0), float2(2.0, in_block[0].fin[i] * 0.5));
            outp_block[0].outp[i].m[0][1] = outp_block[0].outp[i].m[0][1] + 0.25;
            c = outp_block[0].outp[i].m;
            outp_block[0].outp[i].w = outp_block[0].outp[i].m[1] * 2.0 + c[0] * 4.0;
        }
    }
}
"""

ROWS_GLSL = """#version 460
struct Rows { mat2 m; vec2 w; };
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer B0 { float fin[]; };
layout(std430, binding = 1) buffer B1 { layout(row_major) Rows outp[]; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    outp[i].m = mat2(fin[i], 1.0, 2.0, fin[i] * 0.5);
    outp[i].m[0][1] += 0.25;
    mat2 c = outp[i].m;
    outp[i].w = outp[i].m[1] * 2.0 + c[0] * 4.0;
}
"""

# A block without a runtime array: only translations from SPIR-V rewrite it into a buffer block. Its row-major
# mat2x3 is three rows of two floats, 24 bytes, so w is at byte 24 and m[1][2] (column 1, row 2) at byte 20.
BLOCK_GLSL = """#version 460
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer B0 { float fin[]; };
layout(std430, binding = 1) buffer B1 { layout(row_major) mat2x3 m; vec2 w; } outp;
void main() {
    outp.m = mat2x3(fin[0], 1.0, 2.0, 3.0, fin[0] * 0.5, 4.0);
    outp.m[1][2] += 0.25;
    mat2x3 c = outp.m;
    outp.w = vec2(outp.m[0][2], c[1][1]) * 2.0 + c[1].xy;
}
"""

BACKENDS = ("directx", "slang")


def _flat(code):
    return re.sub(r"\s+", " ", code)


def _translate(tmp_path, source, suffix, backend):
    path = tmp_path / f"shader{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _spirv(tmp_path, source):
    glsl = tmp_path / "shader.comp"
    glsl.write_text(source, encoding="utf-8")
    for command in (
        ["glslangValidator", "-V", glsl.name, "-o", "shader.spv"],
        ["spirv-dis", "shader.spv", "-o", "shader.spvasm"],
    ):
        result = subprocess.run(command, capture_output=True, text=True, cwd=tmp_path)
        assert result.returncode == 0, result.stdout + result.stderr
    return (tmp_path / "shader.spvasm").read_text(encoding="utf-8")


def _assert_rows_by_row(code):
    flat = _flat(code)
    # m[0][1] is row 1, column 0: byte 8 of the 24-byte element, not byte 4 as in a column-major mat2.
    assert re.search(r"\.Store\(\(i \* 24 \+ 8\), asuint\(", flat), code
    assert not re.search(r"\.Store\(\(i \* 24 \+ 4\)", flat), code
    # The matrix is stored and read through its transpose's columns, which are its rows.
    assert "transpose(transpose(" in flat, code
    assert "row_major" not in flat, code


def _dxc(tmp_path, code, entry):
    shader = tmp_path / "out.hlsl"
    shader.write_text(code, encoding="utf-8")
    for extra in ([], ["-spirv", "-fspv-target-env=vulkan1.1"]):
        result = subprocess.run(
            [shutil.which("dxc"), "-T", "cs_6_6", "-E", entry, "out.hlsl"] + extra,
            capture_output=True,
            text=True,
            cwd=tmp_path,
            timeout=300,
        )
        assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("backend", BACKENDS)
def test_imported_block_of_row_major_structs_stores_rows(tmp_path, backend):
    _assert_rows_by_row(_translate(tmp_path, IMPORTED_ROWS, ".cgl", backend))


@pytest.mark.skipif(shutil.which("dxc") is None, reason="dxc is not available")
def test_imported_block_of_row_major_structs_compiles_with_dxc(tmp_path):
    code = _translate(tmp_path, IMPORTED_ROWS, ".cgl", "directx")
    _dxc(tmp_path, code, "CSMain")


needs_glslang = pytest.mark.skipif(
    shutil.which("glslangValidator") is None or shutil.which("spirv-dis") is None,
    reason="glslangValidator or spirv-dis is not available",
)


@needs_glslang
@pytest.mark.parametrize("backend", BACKENDS)
def test_spirv_block_of_row_major_structs_stores_rows(tmp_path, backend):
    assembly = _spirv(tmp_path, ROWS_GLSL)
    assert "RowMajor" in assembly
    _assert_rows_by_row(_translate(tmp_path, assembly, ".spvasm", backend))


@needs_glslang
@pytest.mark.parametrize("backend", BACKENDS)
def test_spirv_block_with_a_row_major_member_stores_rows(tmp_path, backend):
    code = _translate(tmp_path, _spirv(tmp_path, BLOCK_GLSL), ".spvasm", backend)
    flat = _flat(code)
    # Three rows of two floats: the rows at bytes 0, 8 and 16, m[1][2] at 20 and w at 24.
    for offset in (0, 8, 16, 24):
        assert re.search(rf"\.Store2\(\s*{offset},", flat), code
    assert re.search(r"\.Store\(\s*20,", flat), code
    assert not re.search(r"\.Store3\(", flat), code


@needs_glslang
@pytest.mark.skipif(shutil.which("dxc") is None, reason="dxc is not available")
@pytest.mark.parametrize("source", [ROWS_GLSL, BLOCK_GLSL], ids=["rows", "block"])
def test_spirv_row_major_blocks_compile_with_dxc(tmp_path, source):
    code = _translate(tmp_path, _spirv(tmp_path, source), ".spvasm", "directx")
    _dxc(tmp_path, code, "CSMain")
