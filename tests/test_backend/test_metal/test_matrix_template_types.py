"""``matrix<float, 3, 2>`` is ``float3x2``, also at the parameters of a template."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

SOURCE = """
#include <metal_stdlib>
using namespace metal;
struct Frag { typedef matrix<float, 2, 2> square; };
template <typename T, int C>
metal::matrix<T, C, 2> filled(T a) {
  metal::matrix<T, C, 2> m = metal::matrix<T, C, 2>(T(0));
  for (int i = 0; i < C; i++) { m[i] = vec<T, 2>(a + i, a * i); }
  return m;
}
void grow(thread matrix<float, 2>& d, Frag::square by) { d = d * by; }
kernel void run(const device float* p [[buffer(0)]], device float* o [[buffer(1)]]) {
  matrix<float, 2, 2> a(p[0]);
  grow(a, matrix<float, 2, 2>(p[1], p[0], p[2], p[1]));
  o[0] = a[0][0]; o[1] = a[0][1]; o[2] = a[1][0]; o[3] = a[1][1];
  const float3x2 f = filled<float, 3>(p[1]);
  o[4] = f[2].x; o[5] = f[2].y;
}
"""


def test_metal_output_uses_the_alias(tmp_path):
    path = tmp_path / "matrix.metal"
    path.write_text(SOURCE, encoding="utf-8")
    output = crosstl.translate(str(path), "metal")
    assert "matrix<" not in output and "matrix_u3c" not in output
    assert re.search(r"void grow\(thread float2x2 ?& ?d, float2x2 by\)", output)
    assert re.search(r"float3x2 filled\w*\(float a\)", output)


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan"])
def test_values(tmp_path, target):
    buffers = [("f", [2.0, 3.0, 5.0]), ("f", [0.0] * 6)]
    values = kernel_values(tmp_path, SOURCE, target, buffers, 1)
    assert values[1] == [6.0, 4.0, 10.0, 6.0, 5.0, 6.0]


def test_a_matrix_of_the_program_stays_its_own(tmp_path):
    path = tmp_path / "own.metal"
    path.write_text(
        """
#include <metal_stdlib>
template <typename T, int C, int R> struct matrix { T cells[C * R]; };
kernel void run(device float* o [[buffer(0)]]) { matrix<float, 2, 2> m; m.cells[3] = 1.0f; o[0] = m.cells[3]; }
""",
        encoding="utf-8",
    )
    output = crosstl.translate(str(path), "metal")
    assert "float2x2" not in output
    assert "cells[4]" in output or "cells[2 * 2]" in output
