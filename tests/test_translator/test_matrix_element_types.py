"""Matrices of integers, booleans, halves and doubles: products, comparisons, shifts, swizzles and arguments."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

HEADER = """
RWStructuredBuffer<int> i : register(u0);
RWStructuredBuffer<float> o : register(u1);
"""

INTEGERS = HEADER + """
struct Pair { int2x2 m; int3x2 w; };
int2x2 square(int2x2 m) { return mul(m, m); }
int2x3 scaled(int2x3 m, int k) { return m * k; }
void advance(inout int2x2 m, int2x2 t) { m = mul(m, t); }
[numthreads(1, 1, 1)]
void main() {
    int u = i[0];
    int2x3 a = int2x3(1, 2, 3, u, 5, 6);
    int3x2 b = int3x2(1, -2, 3, 4, 5, u + 1);
    int2x2 c = int2x2(3, 1, u, 2);
    o[0] = mul(a, b)[1][0];
    o[1] = transpose(transpose(c))[u][1];
    int2x2 r = c;
    r[u] += mul(int2(-1, -1), a).yz;
    o[2] = r[1][0] + r[0][1] * 10;
    o[3] = (mul(int3(4, 4, -1), int3x3(-3, -1, -1, 5, -3, 2, 4, 1, 0)) * a[1][0])[1];
    o[4] = ((c * 3 - c) * -c)[1][0];
    o[5] = mul(int2x2(1, 2, 3, 4), int2x3(4, 3, -2, 5, 4, -1))[1][0];
    o[6] = (-mul(c, a) * (a * 2))[1][0];
    o[7] = (scaled(a, 3) - int2x3(1, 1, 2, 2, 3, 3))[0][2];
    o[8] = ((int2x2)int2x3(c._12_22_11, int3(-2, 1, 0).yzy))[1][0];
    int2x2 t = int2x2(1, 1, 1, 0) + u;
    int2x2 s = mul(int2x2(1, 2, 3, 4) + u, t);
    s = mul(t, s);
    advance(s, t);
    s = transpose(square(s));
    Pair p;
    p.m = s;
    p.w = int3x2(1, 2, 3, 4, 5, 6);
    p.w = mul(p.w, p.m);
    p.m = p.m - s / 2;
    int3x2 q[2];
    q[0] = p.w;
    q[1] = q[0] + 1;
    q[0] = q[1] * q[0];
    o[9] = s[0][1];
    o[10] = p.w[2][1];
    o[11] = p.m[1][0];
    o[12] = q[0][0][0] - q[1][0][0];
}
"""

SELECTED = HEADER + """
[numthreads(1, 1, 1)]
void main() {
    int k = i[0];
    float2x3 a = float2x3(1, 2, 3, 4, 5, 6) + k, b = float2x3(6, 5, 4, 3, 2, 1);
    int2x3 c = int2x3(1, 2, 3, 4, 5, -6) + k;
    bool2x3 greater = a > b;
    float2x3 larger = select(greater, a, b);
    int2x3 other = select(c > 3, 1, c);
    o[0] = larger[0][0];
    o[1] = larger[1][0];
    o[2] = select(greater, a, 2.0)[0][1];
    o[3] = other[1][1] * 10 + other[0][1];
    int2x3 shifted = (int2x3)((uint2x3)c >> k) + (int2x3)(c << k);
    o[4] = shifted[1][0];
    o[5] = ((uint2x3)c & 5u)[1][0];
    o[6] = (c | 8)[0][1];
    o[7] = ((c ^ 1) + 1)[1][0];
    o[8] = (2 << c)[0][1];
    o[9] = all(c > -6) ? 1 : 0;
}
"""

HALVES = HEADER + """
[numthreads(1, 1, 1)]
void main() {
    float16_t2x3 a = float16_t2x3(1, 2, 3, 4, 5, 6);
    float16_t2 h = float16_t2(1, 2) * (float16_t)i[0];
    o[0] = mul(h * (float16_t)2, a * a).y;
    o[1] = mul(a * a, float16_t3(1, 1, 2)).y;
    o[2] = mul(h, mul(a * a, float16_t3(1, 2, 1)));
    float16_t2 whole;
    float16_t2 part = modf(h + (float16_t)0.25, whole);
    o[3] = part.y + whole.y;
    modf(a[1] * (float16_t)1.5, a[0]);
    o[4] = a[0].y;
}
"""

DOUBLES = HEADER + """
[numthreads(1, 1, 1)]
void main() {
    double a = i[0];
    double2x3 m = double2x3(a, 2, 3, 4, 5, 6);
    double3x2 n = double3x2(a, 2, 3, 4, 5, 6);
    o[0] = float(mul(double2x3(a, 2, 3, 4, 5, 6), double3x2(1, 2, 3, 4, 5, a))[1][0]);
    o[1] = float((double2x3(a, 2, 3, 4, 5, 6) * m)[1][2]);
    o[2] = float(((double2x2)double2x3(a, 2, 3, 4, 5, 6))[1][0]);
    o[3] = float(double2x3(double3(a, 2, 3), double3(4, 5, 6))[i[1]].y);
    double2 v = mul(mul(m, n), transpose(double2x2(2.0L, 5.0L, -3.0L, 2.0L))._12_11);
    o[4] = float(v.x);
    o[5] = float(mul(mul(mul(m, n), double2x2(double2(-3.0L, 1.0L), double2(5.0L, 5.0L))), double2(a, 2)).y);
    o[6] = float((m * a)._13_21.y);
}
"""


PROGRAMS = {
    "integers": (
        INTEGERS,
        [46, 2, 4, -17, -2, 32, -6, 7, 1, 38350, 373964, 22420, -69976064],
    ),
    "selected": (SELECTED, [6, 5, 5, 13, 12, 5, 11, 5, 16, 1]),
    "halves": (HALVES, [108, 113, 222, 2.25, 7]),
    "doubles": (DOUBLES, [49, 36, 4, 5, -10, 911, 4]),
}
# DXC's SPIR-V output has no comparisons or shifts of matrices, and WGSL has no doubles.
UNSUPPORTED = {("selected", "directx"), ("doubles", "wgsl")}


@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl", "wgsl", "slang"])
@pytest.mark.parametrize("name", sorted(PROGRAMS))
def test_values_of_matrices(tmp_path, name, target):
    if (name, target) in UNSUPPORTED:
        pytest.skip("the target or its compiler has no such operation")
    source, expected = PROGRAMS[name]
    buffers = [("i", [1, 1]), ("f", [0.0] * len(expected))]
    values = kernel_values(
        tmp_path, source, target, buffers, 1, ".hlsl", dx_layout=target == "directx"
    )[1]
    assert values == expected


def _translated(tmp_path, source, target):
    path = tmp_path / "matrices.hlsl"
    path.write_text(source)
    return crosstl.translate(str(path), target, format_output=False)


def test_metal_holds_integer_matrices_as_arrays_of_columns(tmp_path):
    code = _translated(tmp_path, INTEGERS, "metal")
    assert "int2x2" not in code
    # A product whose operand is its destination is computed before the first column is stored.
    result = re.search(
        r"auto (\w+) = cgl_rule_matrix_mul_i3x2_i2x2\(p\.w, p\.m\);\n", code
    )
    assert result is not None
    assert re.search(rf"p\.w\[(\w+)\] = {result.group(1)}\[\1\];", code)


def test_direct3d_keeps_operations_on_whole_matrices(tmp_path):
    code = _translated(tmp_path, SELECTED, "directx")
    assert "int2x3((uint2x3(c) >> k)) + int2x3((c << k))" in code
    assert "((int(2) << c))[0][1]" in code
    assert re.search(r"int2x3 other = select\(\(c > 3\), .*, c\);", code)
