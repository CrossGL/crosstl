"""Rust output of matrices whose column and row counts differ, of the comma operator and of Boolean vector masks."""

import re
import shutil
import subprocess

import pytest

import crosstl
from tools.coverage import validators

MATRICES = """#version 450
layout(local_size_x = 1) in;
layout(binding = 0, std430) buffer Values { float o[]; };
const mat2x3 K = mat2x3(1.0, 2.0, 3.0, 4.0, 5.0, 6.0);
struct Frame { mat4x3 basis; };
mat3x4 twice(mat3x4 m, inout mat2x3 k) { k += K; k[1] *= 2.0; return m * 2.0; }
void main() {
    mat2x3 k = K;
    mat3x4 m = mat3x4(1.0);
    m[1] = vec4(o[0] + 1.0, 2.0, 3.0, 4.0);
    m = twice(m, k);
    mat2x4 p = m * k;
    vec3 r = vec4(1.0, 2.0, 3.0, 4.0) * m;
    Frame f;
    f.basis = mat4x3(1.0);
    f.basis[3] = vec3(1.0, 2.0, 3.0);
    mat3 square = K * transpose(K);
    int i = int(o[9]) + 1;
    m[i].z = 9.0;
    o[0] = k[1].z;
    o[1] = p[1].y + r.y;
    o[2] = (f.basis * vec4(1.0)).z;
    o[3] = square[2].x + m[i].x;
    o[4] = (m / 3.0 - m)[1][2];
    o[5] = matrixCompMult(k, K)[0].y + outerProduct(vec3(1.0, 2.0, 3.0), vec2(3.0, 4.0))[1].z;
    k *= mat2(2.0);
    o[6] = (-k)[0].x + (2.0 * k)[1].y + (k == K ? 1.0 : 0.0) + mat2(m)[1].y + mat3x2(k)[0].y;
}
"""

BLOCKS = """#version 450
layout(local_size_x = 1) in;
layout(binding = 0, std430) buffer Values { float o[]; };
layout(binding = 1, std430) buffer Pairs { mat3x2 m[]; };
layout(binding = 2, std140) uniform Frame {
    mat4x3 a;
    layout(row_major) mat4x3 b;
    mat2x4 c;
    mat3x2 d[2];
};
void main() {
    o[0] = (a * vec4(1.0)).x + b[3].x + c[1].w + d[1][2].y;
    o[1] = (m[0] * vec3(1.0)).y;
    m[1] = d[0];
}
"""

EXPRESSIONS = """#version 450
layout(local_size_x = 1) in;
layout(binding = 0, std430) buffer Values { float o[]; };
void main() {
    int a = 1, b = 2;
    bvec3 x = lessThan(vec3(o[0], 1.0, 2.0), vec3(1.5));
    bvec3 y = bvec3(true, false, false);
    o[0] = float((a++, b += a, b));
    o[1] = float(equal(x, y).y) + 2.0 * float(notEqual(x, y).y) + 4.0 * float(equal(x, y).z);
}
"""


def _translate(tmp_path, source):
    path = tmp_path / "kernel.comp"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="rust", format_output=False)


def test_only_the_matrices_a_program_uses_are_defined(tmp_path):
    code = _translate(tmp_path, BLOCKS)
    assert "pub struct Mat3x2 {" in code and "pub struct Mat4x3 {" in code
    assert "pub struct DMat" not in code
    square = (
        MATRICES[: MATRICES.index("const mat2x3")]
        + "void main() { o[0] = mat3(o[1])[0].x; }"
    )
    assert "pub struct" not in _translate(tmp_path, square)


@pytest.mark.parametrize("source", [MATRICES, BLOCKS, EXPRESSIONS])
def test_rust_output_compiles(tmp_path, source):
    if not validators.available("rust"):
        pytest.skip("no Rust compiler for the generated program")
    verdict = validators.validate("rust", _translate(tmp_path, source), "compute")
    assert verdict.accepted, verdict.log


def test_comma_and_mask_expressions_have_their_glsl_values(tmp_path):
    code = _translate(tmp_path, EXPRESSIONS)
    assert re.search(r"a \+= 1.*b \+= a; b \}", code)
    assert "^" in code and "(!(" in code
    rustc = shutil.which("rustc")
    if rustc is None:
        pytest.skip("rustc is not installed")
    comma = re.search(r"= \((\{.*\}) as f32\);", code).group(1)
    program = tmp_path / "probe.rs"
    program.write_text(
        f'fn main() {{ let mut a = 1; let mut b = 2; let v = {comma}; println!("{{}}", v * 100 + a); }}\n',
        encoding="utf-8",
    )
    binary = tmp_path / "probe"
    subprocess.run(
        [rustc, "-A", "warnings", str(program), "-o", str(binary)], check=True
    )
    ran = subprocess.run([str(binary)], capture_output=True, text=True, check=True)
    assert int(ran.stdout) == 402
