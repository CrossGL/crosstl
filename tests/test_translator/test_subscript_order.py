"""Places such as ``grid[i][i++]`` in HLSL and Slang, whose subscripts change one another.

DXC evaluates the index of an array before the array, so the last subscript first, and a vector, a matrix or a buffer
before its index. slangc evaluates all from the first to the last, a matrix's row before its column. The values are
those that DXC and slangc compute for the constants of these programs. Only for ``up(grid[i][i++])`` DXC evaluates the
place twice, to load and to store the argument, and here it is evaluated once.
"""

import pytest

from tests.kernel_value_helpers import kernel_values

TARGETS = ("vulkan", "directx", "opengl", "wgsl", "slang")

HLSL = """
struct S { uint a[3]; uint3 v; };
struct R { uint g[3][3]; uint2 e[3]; };
RWStructuredBuffer<float> o : register(u0);
RWStructuredBuffer<R> rb : register(u1);
groupshared uint gs[3][3];
uint two(uint a, uint c) { return a * 10u + c; }
void up(inout uint x) { x += 1u; }
[numthreads(1, 1, 1)] void main() {
  uint q[3][3], t[2][3][3], i, j; S s[3]; uint2 z[3] = { uint2(0, 1), uint2(2, 3), uint2(4, 5) };
  for (i = 0u; i < 9u; i++) {
    q[i / 3u][i % 3u] = i; gs[i / 3u][i % 3u] = i + 1u;
    rb[1].g[i / 3u][i % 3u] = i + 2u; rb[1].e[i / 3u][i & 1u] = i + 3u;
    s[i / 3u].a[i % 3u] = i; s[i / 3u].v[i % 3u] = i / 3u + i % 3u * 10u;
  }
  for (i = 0u; i < 18u; i++) t[i / 9u][(i / 3u) % 3u][i % 3u] = i;
  float3x3 m = float3x3(0, 1, 2, 3, 4, 5, 6, 7, 8); float3x3 a[2] = { m, m + 9.0 }; int h[2][2] = { { 1, 2 }, { 3, 4 } };
  STATEMENTS
}
"""
ARRAYS = {
    "o[0] = q[j][j++];": 7,
    "o[1] = s[j].a[j++];": 7,
    "o[2] = t[j - 1u][j++][j];": 13,
    "o[3] = t[j][j--][j];": 4,
    "o[4] = gs[j][j++];": 8,
    "o[5] = rb[1].g[j][j++];": 9,
    "o[6] = two(q[j][j--], 0u);": 10,
    "q[j][j++] = 50u; o[7] = q[1][1] * 100u + q[2][1];": 450,
    "q[j][j++] = 7u; q[j - 1u][j--] += 7u; o[8] = q[0][2] * 100u + q[1][2];": 905,
    "gs[j++][j]++; o[9] = gs[1][1] * 100u + gs[1][2];": 606,
    "up(rb[1].g[j][j++]); o[10] = rb[1].g[1][1] * 100u + rb[1].g[2][1];": 610,
    "j = 0u; h[j][j++] -= 9; o[11] = h[0][0] * 100 + h[1][0];": 94,
}
OTHERS = {
    "o[0] = s[j].v[j++];": 11,
    "o[1] = m[j][j++];": 4,
    "o[2] = m[j++][j];": 5,
    "o[3] = a[j][j--][j];": 12,
    "j = 0u; z[j][j++] = 9u; o[4] = z[0].x * 100u + z[1].x * 10u + z[0].y;": 921,
    "o[5] = rb[1].e[j][j++];": 8,
    "m[j][j++] += 7.0; o[6] = m[1][1] * 10.0 + m[2][1];": 117,
    "s[j].v[j++] = 77u; o[7] = s[1].v[1] * 100u + s[2].v[1];": 7712,
    "j = 0u; up(z[j][j++]); o[8] = z[0].x * 100u + z[1].x * 10u + z[0].y;": 1021,
    "rb[1].e[j][j--] = 4u; o[9] = rb[1].e[1][1] * 100u + rb[1].e[0][1] * 10u + rb[1].e[1][0];": (
        447
    ),
}


def _values(tmp_path, source, target, count, suffix):
    buffers = [("f", [0.0] * count), ("I", [0] * 30)][: 2 if "rb" in source else 1]
    dx_layout = target == "directx"
    return kernel_values(
        tmp_path, source, target, buffers, 1, suffix=suffix, dx_layout=dx_layout
    )[0]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("program", [ARRAYS, OTHERS], ids=["arrays", "others"])
def test_hlsl_evaluates_the_index_of_an_array_first(tmp_path, program, target):
    statements = "\n  ".join(f"{{ j = 1u; {statement} }}" for statement in program)
    source = HLSL.replace("STATEMENTS", statements)
    values = _values(tmp_path, source, target, len(program), ".hlsl")
    assert values == list(program.values())


SLANG = """
RWStructuredBuffer<float> o;
[shader("compute")] [numthreads(1, 1, 1)] void main() {
  float3x3 m = float3x3(0, 1, 2, 3, 4, 5, 6, 7, 8); uint j = 1u; float q[2][2] = { { 1, 2 }, { 3, 4 } };
  o[0] = m[j][j++]; j = 1u; o[1] = m[j++][j]; j = 1u; m[j][j--] = 50.0; o[2] = m[1][1] * 10.0 + m[0][1];
  j = 1u; m[j--][j] += 50.0; o[3] = m[1][0]; float3x3 a[2] = { m, m }; j = 1u; o[4] = a[j][j--][j];
  j = 0u; o[5] = q[j][j++]; j = 0u; o[6] = q[j++][j];
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_slang_evaluates_a_matrix_row_first(tmp_path, target):
    values = _values(tmp_path, SLANG, target, 7, ".slang")
    assert values == [4, 5, 501, 53, 53, 1, 2]
