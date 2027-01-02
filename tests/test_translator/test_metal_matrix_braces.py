"""``float2x2 m = {{1, 2}, {3, 4}}``: braces of a matrix call its constructor with vectors ([over.match.list]/1)."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tests.metal_compiler import compile_where_available

TARGETS = [
    target
    for target in ("directx", "opengl", "vulkan", "wgsl", "slang")
    if target in VALUE_TARGETS
]
HEAD = """
#include <metal_stdlib>
using namespace metal;
"""
DECLARED = HEAD + """
constant float2x2 table[2] = { { {1, 2}, {3, 4} }, { float2(5, 6), {7, 8} } };
struct Holder { float2x3 m; float k; };
kernel void run(device float* out [[buffer(0)]], const device float* in [[buffer(1)]]) {
  const float3x3 a = { {in[0], -2, 3}, {4, 5, 6}, {7, 8, 9} };
  float2x2 b{ {1, 2}, {3, in[1]} };
  float2x2 c = float2x2{ {1, 2}, {3, in[1]} };
  Holder h = { { {1, 2, 3}, {4, 5, 6} }, 7 };
  half2x2 d = { {1, 2}, half2(3, 4) };
  float3x3 e = float3x3({in[0], 1, 2}, {3, 4, 5}, {6, 7, 8});
  float2x2 z = {};
  float3 s = a * float3(1, 10, 100); out[0] = s.x; out[1] = s.y; out[2] = s.z;
  float2 t = b * float2(1, 10); out[3] = t.x; out[4] = t.y;
  out[5] = c[1][0]; out[6] = c[0][1]; out[7] = h.m[1][0]; out[8] = h.m[0][2]; out[9] = h.k; out[10] = d[1][0]; out[11] = e[2][1];
  out[12] = z[0][0] + z[1][1]; out[13] = table[int(in[1])][0][1]; out[14] = table[1][1][0];
}
"""
ELSEWHERE = HEAD + """
typedef float2x2 Turn;
struct Pair { float2x2 m[2]; float k; };
struct Kept { float2x2 m{ {1, 2}, {3, 4} }; float k = 2; };
struct Made { float2x2 m; Made(float a) : m{ {a, 2}, {3, a} } {} };
constant Pair pairs = { { { {1, 2}, {3, 4} }, { {5, 6}, {7, 8} } }, 9 };
constant float2x2 grid[2][2] = { { { {1, 2}, {3, 4} }, { {5, 6}, {7, 8} } }, { { {9, 10}, {11, 12} }, { {13, 14}, {15, 16} } } };
constexpr constant float3x3 rgb = { {1, 0, 0}, {0.5, 1, 0}, {0, 0, 1} };
static float2 apply(float2x2 m, float2 v) { return m * v; }
static float2x2 make(float a) { return { {a, 0}, {1, a} }; }
template <typename T> T corner(T a, T b) { matrix<T, 2, 2> m = { {a, b}, {b, a} }; return m[1][0] * T(3) + m[1][1]; }
kernel void run(device float* out [[buffer(0)]], const device float* in [[buffer(1)]]) {
  float2 v = float2(in[0], in[1]);
  float2 a = apply({ {1, 2}, {3, 4} }, v); out[0] = a.x; out[1] = a.y;
  float2x2 m; m = { {v}, {5, 6} }; out[2] = m[0][1]; out[3] = m[1][0];
  m = make(in[1]); out[4] = m[0][0] + m[1][0];
  Turn t = { {v.x, 1}, v }; out[5] = t[0][0]; out[6] = t[1][1];
  Pair p = { { { {1, 2}, {3, v.y} }, { {5, 6}, {7, 8} } }, 9 }; out[7] = p.m[0][1][1]; out[8] = p.m[1][0][1]; out[9] = p.k;
  out[10] = pairs.m[int(in[0])][1][0]; out[11] = grid[1][int(in[0])][1][1]; out[12] = rgb[1][0];
  Kept k; out[13] = k.m[1][0] + k.k;
  Made d(in[1]); out[14] = d.m[1][1] * 10 + d.m[1][0];
  out[15] = corner<float>(in[0], in[1]);
}
"""
PROGRAMS = {
    "declared": (
        DECLARED,
        [2, 1],
        [742, 848, 963, 31, 12, 3, 2, 4, 3, 7, 3, 7, 0, 6, 7, 0],
    ),
    "elsewhere": (
        ELSEWHERE,
        [1, 2],
        [7, 10, 2, 5, 3, 1, 2, 2, 6, 9, 7, 16, 0.5, 5, 23, 7],
    ),
}


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("name", PROGRAMS)
def test_braces_of_a_matrix_have_the_values_of_metal(tmp_path, name, target):
    source, given, expected = PROGRAMS[name]
    out, _ = kernel_values(
        tmp_path, source, target, [("f", [0.0] * len(expected)), ("f", given)], 1
    )
    assert out == expected


@pytest.mark.parametrize("name", PROGRAMS)
def test_metal_output_calls_the_constructors(tmp_path, name):
    path = tmp_path / "kernel.metal"
    path.write_text(PROGRAMS[name][0], encoding="utf-8")
    code = crosstl.translate(str(path), "metal", format_output=False)
    assert "float2x2(float2(1.0, 2.0), float2(3.0, 4.0))" in code or (
        "float2x2(float2(1, 2), float2(3, 4))" in code
    )
    compile_where_available(tmp_path, code)
