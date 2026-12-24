"""Componentwise matrix arithmetic in Rust output (:mod:`crosstl.translator.codegen.rust_matrix_arithmetic`).

glam has no sum, difference or quotient of a scalar and a matrix, no quotient of two matrices and no componentwise
product: rustc rejected the first ones and ``matrixCompMult`` was refused. ``++`` of a float vector or matrix added an
integer, and ``floatBitsToUint`` of a literal called a method on a number without a type. The program is compiled with
rust-gpu and run on a host Vulkan runtime where they are available.
"""

from __future__ import annotations

import shutil
import subprocess

import pytest

import crosstl
from tests.test_translator.test_slang_value_resizes import run_compute
from tools.coverage import rustgpu

PROGRAM = """
#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer A { float a[]; };
layout(std430, binding = 1) buffer B { uint b[]; };
void put(int at, mat2 m) {
    a[at * 4] = m[0][0]; a[at * 4 + 1] = m[0][1]; a[at * 4 + 2] = m[1][0]; a[at * 4 + 3] = m[1][1];
}
void main() {
    if (gl_GlobalInvocationID.x > 0u) { return; }
    mat2 y = mat2(a[0], a[1], a[2], a[3]);
    put(1, y + 1.0);
    put(2, 2.0 - y);
    put(3, 4.0 / y);
    put(4, y / (y * 2.0));
    put(5, matrixCompMult(y, y));
    mat2 z = y;
    z += 3.0;
    put(6, z);
    z -= a[1];
    put(7, z);
    z /= y;
    put(8, z);
    z = y;
    mat2 before = z++;
    --before;
    put(9, z);
    put(10, before);
    vec3 v = vec3(a[0]);
    v++;
    a[44] = v.y;
    b[0] = floatBitsToUint(7.0);
    b[1] = uint(floatBitsToInt(-1.5));
    b[2] = floatBitsToUint(2.0 * 3.0);
}
"""
FIRST = [1.0, 2.0, 4.0, 8.0]
EXPECTED = [
    *FIRST,
    *(2.0, 3.0, 5.0, 9.0),
    *(1.0, 0.0, -2.0, -6.0),
    *(4.0, 2.0, 1.0, 0.5),
    *(0.5, 0.5, 0.5, 0.5),
    *(1.0, 4.0, 16.0, 64.0),
    *(4.0, 5.0, 7.0, 11.0),
    *(2.0, 3.0, 5.0, 9.0),
    *(2.0, 1.5, 1.25, 1.125),
    *(2.0, 3.0, 5.0, 9.0),
    *(0.0, 1.0, 3.0, 7.0),
    2.0,
]


def translate(tmp_path, source, suffix="comp"):
    path = tmp_path / f"program.{suffix}"
    path.write_text(source.strip() + "\n", encoding="utf-8")
    return crosstl.translate(str(path), backend="rust", format_output=False)


def test_scalar_operands_repeat_and_quotients_go_column_by_column(tmp_path):
    code = translate(tmp_path, PROGRAM)
    assert "(y + Mat2::from_cols_array(&[1.0; 4]))" in code
    assert "(Mat2::from_cols_array(&[2.0; 4]) - y)" in code
    assert (
        "{ let __a = 4.0; let __b = y; "
        "Mat2::from_cols(__a / __b.x_axis, __a / __b.y_axis) }"
    ) in code
    assert (
        "{ let __a = y; let __b = y; "
        "Mat2::from_cols(__a.x_axis * __b.x_axis, __a.y_axis * __b.y_axis) }"
    ) in code
    assert "z += Mat2::from_cols_array(&[3.0; 4]);" in code
    assert "v += 1.0;" in code
    assert "f32::to_bits((7.0))" in code
    # glam has these: a matrix scaled by a scalar, and the linear algebra product.
    assert "(y * 2.0)" in code


@pytest.mark.parametrize("operator", ["+", "-", "/"])
def test_hlsl_matrices_and_double_matrices(tmp_path, operator):
    hlsl = f"""
        RWStructuredBuffer<float> outp : register(u0);
        [numthreads(1, 1, 1)]
        void main(uint3 id : SV_DispatchThreadID) {{
            float3x3 m = (float3x3)outp[0];
            float3x3 n = 2.0 {operator} m;
            outp[1] = (n * m)[0][0];
        }}
    """
    code = translate(tmp_path, hlsl, "hlsl")
    assert "Mat3::from_cols(__a.x_axis * __b.x_axis" in code
    glsl = f"""
        #version 450
        layout(local_size_x = 1) in;
        layout(std430, binding = 0) buffer A {{ double a[]; }};
        void main() {{
            dmat4 m = dmat4(a[0]);
            m = a[1] {operator} m;
            a[2] = m[0][0];
        }}
    """
    assert "DMat4::from_cols" in translate(tmp_path, glsl)


def test_the_program_computes_the_glsl_values(tmp_path):
    command = rustgpu.command(rustgpu.TARGET)
    if not command:
        pytest.skip(
            "rust-gpu is not built; set CROSSTL_COVERAGE_RUST_GPU to a built checkout"
        )
    (tmp_path / "generated.rs").write_text(
        translate(tmp_path, PROGRAM), encoding="utf-8"
    )
    result = subprocess.run(
        [*command, "generated.rs", "--out-dir", str(tmp_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    if not shutil.which("spirv-dis"):
        pytest.skip("spirv-dis is not installed")
    [module] = tmp_path.glob("*.spv")
    values = FIRST + [0.0] * (len(EXPECTED) - len(FIRST))
    floats, words = run_compute(tmp_path, module, [("f", values), ("I", [0, 0, 0])])
    assert floats == EXPECTED
    assert words == [0x40E00000, 0xBFC00000, 0x40C00000]
