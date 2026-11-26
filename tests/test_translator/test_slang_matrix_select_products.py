"""Slang output of products whose operand is a matrix ``select``.

Slang's ``*`` is component-wise and has no overload for a matrix and a vector, so a CrossGL matrix product is written
as ``mul(...)``. The generator decides that from the operands' types, and it did not type a ``select`` call: CrossGL
``select(n, m, c) * v`` was written as ``(c ? m : n) * v``, which slangc 2026.20 rejects with E39999 (no overload for
``'*'`` applicable to ``matrix<float,3,3>, vector<float,3>``). HLSL ``mul(select(c, m, n), v)`` imports to the same
CrossGL product (#5191).
"""

import os
import shutil
import subprocess

import crosstl

MATRIX_SELECT_PRODUCTS = """shader S {
    compute {
        layout(local_size_x = 8, local_size_y = 1, local_size_z = 1) in;
        buffer float* fin;
        buffer float* outp;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            float a = fin[i];
            mat3 m = mat3(vec3(1.0, a, 0.0), vec3(2.0, 0.0, 1.0), vec3(0.0, 3.0, a));
            mat3 n = mat3(1.0);
            vec3 v = vec3(a, 1.0, 2.0);
            vec3 s = select(n, m, a > 0.5) * v;
            vec3 w = v * select(n, m, a > 0.5);
            mat3 q = select(n, m, a > 0.5) * n;
            vec3 z = select(v, w, a > 0.5) * 2.0;
            outp[i] = s.x + s.y * 10.0 + s.z * 100.0 + w.x + q[0][0] + z.y;
        }
    }
}
"""

HLSL_MUL_OF_SELECT = """RWStructuredBuffer<float> fin : register(u0);
RWStructuredBuffer<float> outp : register(u1);
[numthreads(8, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    float a = fin[id.x];
    float3x3 m = float3x3(1.0, a, 0.0, 2.0, 0.0, 1.0, 0.0, 3.0, a);
    float3x3 n = (float3x3)1.0;
    float3 v = float3(a, 1.0, 2.0);
    float3 s = mul(select(a > 0.5, m, n), v);
    outp[id.x] = s.x + s.y * 10.0 + s.z * 100.0;
}
"""


def translate(tmp_path, source, suffix):
    path = tmp_path / f"probe{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend="slang")


def check_with_slangc(tmp_path, output):
    """Compile ``output`` with slangc to validated SPIR-V when slangc is installed."""
    slangc = shutil.which("slangc")
    if slangc is None:
        return
    source = tmp_path / "out.slang"
    source.write_text(output)
    checked = subprocess.run(
        [slangc, str(source), "-target", "spirv", "-entry", "main", "-stage", "compute"]
        + ["-o", str(tmp_path / "out.spv")],
        capture_output=True,
        text=True,
        env={**os.environ, "SLANG_RUN_SPIRV_VALIDATION": "1"},
    )
    assert checked.returncode == 0, checked.stdout + checked.stderr


def test_a_matrix_select_operand_is_multiplied_with_mul(tmp_path):
    output = translate(tmp_path, MATRIX_SELECT_PRODUCTS, ".cgl")
    assert "float3 s = mul((a > 0.5 ? m : n), v);" in output
    assert "float3 w = mul(v, (a > 0.5 ? m : n));" in output
    assert "float3x3 q = mul((a > 0.5 ? m : n), n);" in output
    check_with_slangc(tmp_path, output)


def test_a_vector_select_scaled_by_a_scalar_keeps_the_operator(tmp_path):
    output = translate(tmp_path, MATRIX_SELECT_PRODUCTS, ".cgl")
    line = next(text for text in output.splitlines() if "float3 z = " in text)
    assert "mul(" not in line and "* 2.0" in line


def test_hlsl_mul_of_a_select_reaches_slang_as_mul(tmp_path):
    output = translate(tmp_path, HLSL_MUL_OF_SELECT, ".hlsl")
    assert "mul((a > 0.5 ? m : n), v)" in output
    check_with_slangc(tmp_path, output)
