"""The conversions that HLSL does without being told, in every target.

A longer vector is cut to a shorter one or to a scalar, a scalar fills a vector, an overload is chosen by the width of its
parameters, a subscript becomes an integer, and an arithmetic operand stops being ``bool``.
"""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

SOURCE = """
StructuredBuffer<int> a : register(t0);
RWStructuredBuffer<float> o : register(u1);
struct S { float2 pair; int count; float get(float2 v) { return v.y * pair.x + count / 2; } };
float half_of(float x) { return x / 2; }
float2 cut(float3 x) { return x; }
float first(float3 x) { return x; }
float3 middle(int x) { return float4(1, 2, x, 4); }
float det(float2x2 m) { return m[0][0] * m[1][1] - m[0][1] * m[1][0]; }
float over(float2 x) { return x.x / 2; }
float over(float x) { return x * 3; }
static const float2 FILL = 3;
static const int2 WHOLE = 2.5;
[numthreads(1, 1, 1)]
void main() {
  int I = a[0]; uint U = a[1]; int2 V = int2(a[2], a[3]);
  float R = I * 1.4; bool B = I > 2; float2 g = V; float3 w = float3(V, R);
  float table[3] = { 1, 2, 3 };
  o[0] = half_of(g); o[1] = cut(w).y; o[2] = first(w); o[3] = middle(U).z;
  S s = { w.xy, 5 }; o[4] = s.get(w);
  o[5] = table[R - 6]; table[g.y - 5.5] = 8; o[6] = table[1];
  o[7] = a[R / 2]; o[8] = V[I - 4.0];
  o[9] = (w + V).y; o[10] = w < V; o[11] = (w * 2 - g).x; o[12] = (V == w);
  o[13] = ~B; o[14] = -B; o[15] = (+B) / 2;
  float2x2 m = float2x2(1, 2, 3, 4); int2x2 n = int2x2(1, 2, 3, 4);
  o[16] = mul(m, V).y; o[17] = mul(V, m).y; o[18] = mul(n, g / 4).x; o[19] = mul(U, m)[1][0]; o[20] = mul(m, I)[0][1];
  float3x3 big = float3x3(1, 2, 3, 4, 5, 6, 7, 8, 9); float2x2 cutm = big; o[21] = cutm[1][0]; o[22] = det(big);
  cutm = big * 2; o[23] = cutm[1][1];
  o[24] = over(V); o[25] = over(I); o[26] = FILL.y / 2; o[27] = WHOLE.x + WHOLE.y;
  o[28] = isnan(I) + isinf(V.x); o[29] = ldexp(U, 2); o[30] = fmod(I, 2.5);
  o[31] = faceforward(V, g, 1).y; o[32] = (!V).x + (!(V > 8)).y; float2 list[2] = { V, w.yx }; o[33] = list[1].x + list[0].x / 2;
  o[34] = R * 4294967296; int wrapped = 4294967301; o[35] = wrapped;
}
"""
INPUTS = [5, 3, 9, 7]
EXPECTED = [
    4.5,
    7.0,
    9.0,
    3.0,
    65.0,
    2.0,
    8.0,
    7.0,
    7.0,
    14.0,
    0.0,
    9.0,
    1.0,
    -2.0,
    -1.0,
    0.0,
    55.0,
    46.0,
    5.75,
    9.0,
    10.0,
    4.0,
    -3.0,
    10.0,
    4.5,
    15.0,
    1.5,
    4.0,
    0.0,
    12.0,
    0.0,
    -7.0,
    1.0,
    11.5,
    30064771072.0,
    5.0,
]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_values_after_implicit_conversions(tmp_path, target):
    values = kernel_values(
        tmp_path,
        SOURCE,
        target,
        [("i", INPUTS), ("f", [0.0] * len(EXPECTED))],
        1,
        suffix=".hlsl",
        dx_layout=target == "directx",
    )[1]
    assert values == pytest.approx(EXPECTED, rel=1e-5)


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_literals_beyond_float_are_infinite(tmp_path, target):
    source = """
StructuredBuffer<int> a : register(t0);
RWStructuredBuffer<uint> o : register(u1);
[numthreads(1, 1, 1)]
void main() { o[0] = asuint(a[0] * 1e40); o[1] = asuint(a[0] * -1e39); }
"""
    values = kernel_values(
        tmp_path,
        source,
        target,
        [("i", [1]), ("I", [0, 0])],
        1,
        suffix=".hlsl",
        dx_layout=target == "directx",
    )[1]
    assert values == [0x7F800000, 0xFF800000]


def _crossgl(tmp_path, body, before=""):
    path = tmp_path / "kernel.hlsl"
    path.write_text(
        "RWStructuredBuffer<float> o : register(u1);\n"
        f"{before}[numthreads(1, 1, 1)] void main() {{ {body} }}\n"
    )
    return " ".join(crosstl.translate(str(path), "cgl", format_output=False).split())


def test_arguments_and_results_name_the_components_they_keep(tmp_path):
    code = _crossgl(
        tmp_path,
        "float3 w = o[0]; o[1] = first(w) + cut(w).y;",
        "float first(float x) { return x; } float2 cut(float3 x) { return x; }\n",
    )
    assert "return x.xy;" in code
    assert "first(w.x)" in code


def test_an_equal_width_overload_takes_a_converted_argument(tmp_path):
    code = _crossgl(
        tmp_path,
        "int2 v = o[0]; o[1] = f(v) + f(v.x) + f(1.5);",
        "float f(float2 x) { return x.x; } float f(float x) { return x; }\n",
    )
    assert re.search(r"f\w*\(vec2\(v\)\)", code)
    assert re.search(r"f\w*\(float\(v\.x\)\)", code)


def test_an_exact_overload_keeps_its_argument(tmp_path):
    code = _crossgl(
        tmp_path,
        "int i = o[0]; uint u = i; o[1] = f(i) + f(u);",
        "float f(int x) { return x; } float f(uint x) { return x; }\n",
    )
    assert "(i)" in code and "(u)" in code


@pytest.mark.parametrize("direction", ["out", "inout"])
@pytest.mark.parametrize("value_first", [True, False])
def test_a_writable_overload_keeps_its_lvalue(tmp_path, direction, value_first):
    write = f"void store({direction} float value) {{ value = 2.5; }}\n"
    read = "void store(int value) {}\n"
    code = _crossgl(
        tmp_path,
        "store(o[1]); int i = 0; store(i);",
        read + write if value_first else write + read,
    )
    assert "store(o[1]);" in code
    assert "store(i);" in code


def test_a_vector_alias_can_match_the_writable_overload(tmp_path):
    code = _crossgl(
        tmp_path,
        "Pair pair = float2(o[0], o[2]); o[1] = alter(pair);",
        "typedef float2 Pair;\n"
        "float alter(inout Pair x) { x += 2.0; return x.x * 2.0; }\n"
        "float alter(int2 x) { return float(x.x) + 2.0; }\n",
    )
    assert "alter(pair)" in code


def test_a_double_does_not_match_a_writable_float_parameter_exactly(tmp_path):
    code = _crossgl(
        tmp_path,
        "double x = double(o[0]); o[1] = alter(x);",
        "float alter(inout float x) { x += 2.0; return x * 2.0; }\n"
        "float alter(int x) { return float(x) + 2.0; }\n",
    )
    assert "alter(int(x))" in code


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_writable_and_value_overloads_update_only_the_matching_storage(
    tmp_path, target
):
    source = """
RWStructuredBuffer<float> arr : register(u0);
StructuredBuffer<int> ids : register(t1);
RWStructuredBuffer<float> results : register(u2);
float alter(int dst, float src) { return float(dst) + src; }
float alter(inout float dst, float src) { dst += src; return dst * 2.0; }
[numthreads(4, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    float a = alter(arr[i + 1], 2.0);
    float b = alter(ids[i], 4.0);
    results[i] = a + b;
}
"""
    ids = [2, -4, 1, 7]
    arr, unchanged, results = kernel_values(
        tmp_path,
        source,
        target,
        [("f", [31.0, -1.5, 2.25, -3.0, 0.125, 19.0]), ("i", ids), ("f", [8.0] * 5)],
        1,
        suffix=".hlsl",
        dx_layout=target == "directx",
    )
    assert arr == [31.0, 0.5, 4.25, -1.0, 2.125, 19.0]
    assert unchanged == ids
    assert results == [7.0, 8.5, 3.0, 15.25, 8.0]
