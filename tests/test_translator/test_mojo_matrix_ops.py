"""Matrix operators and matrix built-in functions in Mojo output (``crosstl/translator/codegen/mojo_matrix_ops.py``).

``inverse(m)`` was a function that returned ``m``. ``determinant``, ``outerProduct``, ``matrixCompMult``, every
operation on a non-square matrix and a scalar operand of a matrix were refused or written as Mojo that does not compile.
"""

import subprocess

import pytest

import crosstl
from tools.coverage import validators

GLSL = """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Values { float o[]; };
void put(float x) { uint n = uint(o[63]); o[n] = x; o[63] = float(n + 1u); }
void put2(vec2 v) { put(v.x); put(v.y); }
void put3(vec3 v) { put2(v.xy); put(v.z); }
void main() {
    vec2 a = vec2(1.0, 2.0);
    vec3 b = vec3(1.0, 2.0, 3.0);
    mat2 square2 = mat2(1.0, 2.0, 3.0, 4.0);
    mat3 square3 = mat3(1.0, 0.0, 5.0, 2.0, 1.0, 6.0, 3.0, 4.0, 0.0);
    mat4 square4 = mat4(2.0);
    square4[3] = vec4(1.0, 2.0, 3.0, 1.0);
    mat2x3 tall = mat2x3(1.0, 2.0, 3.0, 4.0, 5.0, 6.0);
    mat3x2 wide = mat3x2(1.0, 2.0, 3.0, 4.0, 5.0, 6.0);

    put(determinant(square2)); put(determinant(square3)); put(determinant(square4));
    put2(inverse(square2)[1]); put3(inverse(square3)[1]); put3(inverse(square4)[3].xyz);
    put3(tall * a); put2(b * tall); put2(a * square2); put3((tall * wide)[2]); put2((wide * tall)[1]);
    put2(transpose(tall)[2]);
    put2(outerProduct(a, b)[2]); put2(matrixCompMult(square2, square2)[1]);
    mat2 sum = square2 + 1; sum *= 2.0; sum -= square2; sum++; sum *= square2;
    put2(sum[1]); put2((12.0 / square2)[1]); put2((-square2)[0]);
    a *= square2; put2(a);
    mat3 larger = mat3(square2); put3(larger[1]); put3(larger[2]); put2(mat2(larger)[1]);
    put(mat4(tall)[3][3]); put(mat4(tall)[1][2]);
    put(square3 == square3 ? 1.0 : 0.0); put(tall != tall ? 1.0 : 0.0);
}
"""
VALUES = [
    *(-2, 1, 8),
    *(1.5, -0.5),
    *(18, -15, 4),
    *(-0.5, -1, -1.5),
    *(9, 12, 15),
    *(14, 32),
    *(5, 11),
    *(29, 40, 51),
    *(49, 64),
    *(3, 6),
    *(3, 6),
    *(9, 16),
    *(36, 43),
    *(4, 3),
    *(-1, -2),
    *(5, 11),
    *(3, 4, 0),
    *(0, 0, 1),
    *(3, 4),
    *(1, 6),
    *(1, 0),
]
HOST = """

def main() raises:
    var o = alloc[Float32](64)
    for i in range(64):
        o[i] = 0.0
    compute_main(o.unsafe_origin_cast[MutAnyOrigin]())
    for i in range(Int(o[63])):
        print(o[i])
"""


def _translate(tmp_path, name, source):
    path = tmp_path / name
    path.write_text(source)
    return crosstl.translate(str(path), backend="mojo", format_output=False)


def test_matrix_operations_compute_what_glsl_specifies(tmp_path):
    code = _translate(tmp_path, "matrices.comp", GLSL)
    mojo = validators.command("mojo")
    if not mojo:
        pytest.skip("Mojo is not installed")
    path = tmp_path / "host.mojo"
    path.write_text(code + HOST)
    result = subprocess.run(
        [*mojo, "run", str(path)], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr
    values = [float(line) for line in result.stdout.split()]
    assert values == pytest.approx(VALUES, abs=1e-5)


def test_only_the_used_matrix_functions_are_written(tmp_path):
    source = """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Values { vec4 o[]; };
void main() { mat4 m = mat4(o[0], o[1], o[2], o[3]); o[4] = inverse(m) * o[5]; }
"""
    code = _translate(tmp_path, "inverse.comp", source)
    assert "values[4] = (_crossgl_matrix_inverse(m) * values[5])" in code
    assert code.count("def _crossgl_matrix_") == 1
    assert "    return m\n" not in code


def test_a_declared_function_replaces_the_built_in(tmp_path):
    source = """#version 330 core
in vec4 v;
out vec4 color;
mat2 inverse(mat2 m) { return mat2(m[1][1], -m[0][1], -m[1][0], m[0][0]) / determinant(m); }
void main() { color = vec4(inverse(mat2(v)) * v.xy, 0.0, 1.0); }
"""
    code = _translate(tmp_path, "inverse.frag", source)
    assert "def inverse(m: CrossGLMatrixF32C2R2) -> CrossGLMatrixF32C2R2:" in code
    assert "(inverse(CrossGLMatrixF32C2R2(" in code
    assert "_crossgl_matrix_inverse" not in code


def test_hlsl_products_are_per_component_or_linear(tmp_path):
    source = """
RWStructuredBuffer<float4> o : register(u0);
[numthreads(1, 1, 1)]
void main() {
    float2x2 a = float2x2(o[1]);
    float2x2 b = float2x2(o[2]);
    float2x2 c = a * b;
    float2x2 d = mul(a, b) / 2;
    o[0] = float4(c[0], d[1]);
}
"""
    code = _translate(tmp_path, "products.hlsl", source)
    assert "var c: CrossGLMatrixF32C2R2 = (a).component_product(b)" in code
    assert "((a * b) / CrossGLMatrixF32C2R2.filled(Float32(2)))" in code
