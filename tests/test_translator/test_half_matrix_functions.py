"""Matrix functions of half matrices and vectors (GLSL 4.60 section 8.6) in Slang, SPIR-V, WGSL and GLSL output."""

import shutil
import subprocess

import pytest

import crosstl

SHADER = """
shader Half {
    compute {
        buffer float* fin;
        buffer float* outp;
        [numthreads(1, 1, 1)]
        void main() {
            half s = half(fin[0]);
            f16vec2 h = f16vec2(s, half(1.0));
            f16vec3 k = f16vec3(s, half(1.0), half(2.0));
            f16mat2 m = f16mat2(h, h);
            f16mat3x2 r = outerProduct(h, k);
            f16mat2 c = matrixCompMult(m, m);
            f16mat2 i = inverse(m);
            f16mat2 d = f16mat2(half(3.0));
            f16mat2x3 t = transpose(r);
            f16vec2 v = m * h;
            f16mat3 z = f16mat3(m);
            outp[0] = float(r[2].y + c[1].x + i[0][1] + d[1][0] + t[0].z + v.x + z[2][2] + determinant(m));
        }
    }
}
"""


def _translate(tmp_path, backend):
    path = tmp_path / "half.cgl"
    path.write_text(SHADER)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _run(command, cwd):
    if shutil.which(command[0]) is None:
        return
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr + result.stdout


def test_slang_keeps_half_matrices(tmp_path):
    code = _translate(tmp_path, "slang")
    assert "half2x2 m = transpose(half2x2(h, h));" in code
    assert "half2x3 r = _crossgl_outer_product_half2x3(h, k);" in code
    assert "half2x2 c = (m * m);" in code
    # Slang's one-scalar constructor sets every element, not the diagonal.
    assert "half2x2 d = half2x2((half(3.0)), 0.0, 0.0, (half(3.0)));" in code
    assert "return half2x2(_crossgl_inverse_float2x2(float2x2(m)));" in code
    (tmp_path / "out.slang").write_text(code)
    _run(
        "slangc out.slang -target spirv -stage compute -entry main -o out.spv".split(),
        tmp_path,
    )


@pytest.mark.parametrize(
    "backend, name, commands",
    [
        (
            "vulkan",
            "out.spvasm",
            ["spirv-as out.spvasm -o out.spv", "spirv-val out.spv"],
        ),
        ("wgsl", "out.wgsl", ["naga out.wgsl"]),
        ("opengl", "out.comp", ["glslangValidator out.comp"]),
    ],
)
def test_targets_without_half_round_the_float_result(tmp_path, backend, name, commands):
    code = _translate(tmp_path, backend)
    assert "round" in code or backend == "vulkan"
    (tmp_path / name).write_text(code)
    for command in commands:
        _run(command.split(), tmp_path)
