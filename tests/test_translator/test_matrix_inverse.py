"""GLSL's ``inverse`` of matrices with small determinants, and of matrices of ``double``.

HLSL and Metal output returned the identity where the determinant was below 1e-8, which an object scaled to a
thousandth of its size already has. HLSL output refused matrices of ``double``. The values are checked on a software
driver.
"""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

SOURCE = """#version 460
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Data { float d[]; };
void main() {
    float s = d[0];
    mat2 two = mat2(s, 0.0, s, 2.0 * s);
    mat3 three = mat3(s, 0.0, 0.0, s, s, 0.0, 0.0, 2.0 * s, s);
    mat4 four = mat4(0.0, s, 0.0, 0.0, -s, 0.0, 0.0, 0.0, 0.0, 0.0, s, 0.0, 3.0, 4.0, 5.0, 1.0);
    mat2 i2 = inverse(two);
    mat3 i3 = inverse(three);
    mat4 i4 = inverse(four);
    for (int c = 0; c < 4; c++) {
        for (int r = 0; r < 4; r++) {
            d[c * 4 + r] = i4[c][r];
            if (c < 3 && r < 3) d[16 + c * 3 + r] = i3[c][r];
            if (c < 2 && r < 2) d[25 + c * 2 + r] = i2[c][r];
        }
    }
}
"""
S = 2.0**-10
N = 1.0 / S
FOUR = [0.0, -N, 0.0, 0.0, N, 0.0, 0.0, 0.0, 0.0, 0.0, N, 0.0]
FOUR += [-4.0 * N, 3.0 * N, -5.0 * N, 1.0]
THREE = [N, 0.0, 0.0, -N, N, 0.0, 2.0 * N, -2.0 * N, N]
TWO = [N, 0.0, -N / 2.0, N / 2.0]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_inverse_of_small_matrices(tmp_path, target):
    buffers = [("f", [S] + [0.0] * 28)]
    (got,) = kernel_values(tmp_path, SOURCE, target, buffers, 1, suffix=".comp")
    assert got == pytest.approx(FOUR + THREE + TWO, rel=1e-6)


def test_inverse_in_metal_output(tmp_path):
    # Metal output is read again and run through SPIR-V.
    path = tmp_path / "source.comp"
    path.write_text(SOURCE)
    metal = crosstl.translate(str(path), backend="metal", format_output=False)
    assert "1.0e-8" not in metal
    got, *_rest = kernel_values(tmp_path, metal, "vulkan", [("f", [S] + [0.0] * 28)], 1)
    assert got == pytest.approx(FOUR + THREE + TWO, rel=1e-6)


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan"])
def test_inverse_of_double_matrices(tmp_path, target):
    source = SOURCE.replace("float", "double").replace("mat", "dmat")
    buffers = [("d", [1.0 / 1024.0] + [0.0] * 28)]
    (got,) = kernel_values(tmp_path, source, target, buffers, 1, suffix=".comp")
    assert got == pytest.approx(FOUR + THREE + TWO, rel=1e-15)
