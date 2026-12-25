"""Integer and boolean matrices in the languages that have floating-point matrices only."""

import pytest

import crosstl
from tests.test_translator.test_memory_views import _results

TARGETS = ["vulkan", "wgsl", "slang"]
KERNEL = """
RWStructuredBuffer<int> o : register(u0);
static const int2x2 K = int2x2(1, 2, 3, 4);
int digits(int2x2 m) { return m[0][0] * 1000 + m[0][1] * 100 + m[1][0] * 10 + m[1][1]; }
int2x2 twice(int2x2 m, int s) { m *= s; m[1] += int2(1, 2); return m; }
void change(inout int2x2 m, out int2x3 z) { m[0][1] = 9; z = int2x3(1, 2, 3, 4, 5, m[0][1]); }
[numthreads(1, 1, 1)]
void main()
{
    int2x2 m = int2x2(o[0], o[1], o[2], o[3]);
    int2x2 q = int2x2(int2(o[4], o[5]), int2(o[6], o[7]));
    int2x3 w = int2x3(1, 2, 3, 4, 5, 6);
CASES
}
"""
# Statements that set ``r``, and its value, where ``m`` is {{1, 2}, {3, 4}} and ``q`` {{5, 6}, {7, 8}}.
CASES = [
    ("r = digits(m);", 1234),
    ("r = digits(m + q);", 6 * 1000 + 8 * 100 + 10 * 10 + 12),
    ("r = digits(q - 2);", 3456),
    ("r = digits(q / int2x2(2, 2, 3, 3));", 2322),
    ("r = digits(q & 3);", 1230),
    ("r = digits(m << 1);", 2468),
    ("r = digits(-m);", -1234),
    ("r = digits(mul(m, q));", 19 * 1000 + 22 * 100 + 43 * 10 + 50),
    ("r = digits(transpose(m));", 1324),
    ("int2 v = mul(m, int2(1, 2)); r = v.x * 100 + v.y;", 511),
    ("int2 v = mul(int2(1, 2), m); r = v.x * 100 + v.y;", 710),
    ("int3 v = mul(int2(1, 2), w); r = v.x * 10000 + v.y * 100 + v.z;", 91215),
    ("r = transpose(w)[2][1] * 10 + w._m10;", 64),
    ("bool2x2 b = m > int2x2(0, 2, 4, 3); r = b[0][0] * 10 + b[1][1];", 11),
    ("r = any(m > 3) * 10 + all(m > 3);", 10),
    ("r = digits(twice(m, 2));", 2480),
    ("r = digits(K * m);", 1000 + 400 + 90 + 16),
    ("int2x3 z; change(q, z); r = digits(q) * 10 + z[1][2];", 59789),
    ("r = digits(max(m, 3));", 3334),
    ("r = digits(clamp(q, int2x2(0, 0, 0, 0), K));", 1234),
    ("float2x2 f = (float2x2)q * 0.5; r = (int)(f[1][0] * 10);", 35),
    ("r = digits((int2x2)((float2x2)q * 0.5));", 2334),
    ("uint2x2 u = (uint2x2)(-m); r = (int)(u[0][1] >> 28);", 15),
    ("int2x2 a[2] = {m, q}; r = digits(a[o[0]]);", 5678),
    ("m[o[0]][0] = 5; m[0] = m[1]; r = digits(m);", 5454),
    ("m = 7; r = digits(m);", 7777),
    ("m++; r = digits(m);", 2345),
    ("int2x2 k = o[0] > 0 ? q : m; r = digits(k);", 5678),
]


@pytest.mark.parametrize("target", TARGETS)
def test_operations_on_integer_matrices(tmp_path, target):
    body = "\n".join(
        f"    {{ int2x2 M = m; int2x2 Q = q; int r = 0; {statements} o[{8 + index}] = r; m = M; q = Q; }}"
        for index, (statements, _) in enumerate(CASES)
    )
    data = [*range(1, 9), *[0] * len(CASES)]
    (result,) = _results(
        tmp_path, target, KERNEL.replace("CASES", body), ".hlsl", [data]
    )
    values = [value - (value >> 31 << 32) for value in result[8:]]
    assert dict(zip([text for text, _ in CASES], values)) == dict(CASES)


LAYOUTS = """
struct S { row_major int2x3 r; int3x2 c; uint k; };
cbuffer C : register(b0) { row_major int2x3 u; int4x3 w[2]; };
RWStructuredBuffer<int> o : register(u0);
RWStructuredBuffer<S> s : register(u1);
RWStructuredBuffer<int2x3> b : register(u2);
[numthreads(1, 1, 1)]
void main()
{
    S t = s[1];
    int2x3 whole = b[0];
    b[1] = whole * 2;
    s[0].r = b[0];
    o[0] = u[0][1]; o[1] = u[1][2]; o[2] = w[1][1][2]; o[3] = s[1].r[0][1]; o[4] = s[1].c[2][1];
    o[5] = t.r[1][0]; o[6] = t.c[2][0]; o[7] = mul(u, int3(1, 0, 0)).y; o[8] = whole[1][0]; o[9] = t.k;
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_integer_matrices_keep_the_bytes_of_the_buffer(tmp_path, target):
    words = list(range(100))
    found = _results(tmp_path, target, LAYOUTS, ".hlsl", [words, words, words, words])
    # WGSL and SPIR-V number the buffers in the order of the registers' classes; each holds its word numbers.
    (o,) = (data for data in found if data[10:20] == words[10:20] and data[0] != 0)
    # ``s[1]`` starts at word 13; ``w`` at register 2, each of its three columns in a register of its own.
    assert o[:10] == [
        1,
        6,
        4 * (2 + 3 + 2) + 1,
        14,
        13 + 6 + 5,
        16,
        13 + 6 + 2,
        4,
        1,
        25,
    ]


@pytest.mark.parametrize("target", ["cuda", "hip", "mojo"])
def test_the_other_languages_without_integer_matrices(tmp_path, target):
    path = tmp_path / "kernel.hlsl"
    path.write_text(KERNEL.replace("CASES", "o[8] = digits(mul(m, transpose(q)) + 1);"))
    text = crosstl.translate(str(path), backend=target, format_output=False)
    assert "cgl_rule_matrix_mul_i2x2_i2x2(" in text and "int2x2 " not in text


def test_a_side_effect_in_a_selection_between_matrices_is_refused(tmp_path):
    path = tmp_path / "kernel.hlsl"
    body = "int i = 0; m = i++ > 0 ? twice(m, i++) : q; o[8] = digits(m);"
    path.write_text(KERNEL.replace("CASES", body))
    with pytest.raises(ValueError, match="integer or boolean matrix"):
        crosstl.translate(str(path), backend="vulkan")
