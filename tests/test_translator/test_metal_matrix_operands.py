"""Both operands of a matrix operator have one element type in Metal output."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
from tests.metal_compiler import compile_where_available

HLSL = """
RWStructuredBuffer<float> o : register(u0);
RWStructuredBuffer<uint> given : register(u1);
float2x2 wide(float16_t2x2 m) { return m; }
float2x2 scaled(float2x2 m, int k) { return m * k; }
void put(uint at, float2x2 m) {
    o[at] = m[0][0]; o[at + 1] = m[0][1]; o[at + 2] = m[1][0]; o[at + 3] = m[1][1];
}
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    int k = int(given[0]);
    uint u = given[1];
    float16_t h = float16_t(k) * float16_t(0.5);
    float f = float(k) * 0.25;
    float2x2 b = float2x2(1, 2, 3, 4);
    float16_t2x2 a = float16_t2x2(b);
    put(0, b * 2);
    put(4, u * b - 1);
    put(8, b * h + a);
    put(12, (float2x2)(a * k) / f);
    a *= f;
    a -= b;
    a = 2 * a + h;
    put(16, wide(a) + scaled(a, k));
    b = a;
    b /= k;
    put(20, k > 5 ? a : b);
    float2 v = mul(b, int2(k, 1)) + mul(a, float2(f, 1));
    float2 w = mul(uint2(u, 1), a) + mul(b, float16_t2(h, 1));
    o[24] = v.x; o[25] = v.y; o[26] = w.x; o[27] = w.y;
    put(28, a * b);
    put(32, mul(b, a));
}
"""
# k is 4, u is 3, h is 2 and f is 1: a becomes 2 * (a - b) + 2, 2 in every element, and b becomes 0.5.
VALUES = [2, 4, 6, 8]
VALUES += [2, 5, 8, 11]
VALUES += [3, 6, 9, 12]
VALUES += [4, 8, 12, 16]
VALUES += [10] * 4
VALUES += [0.5] * 4
VALUES += [6.5, 6.5, 9.5, 9.5]
VALUES += [1] * 4
VALUES += [2] * 4


def _metal(tmp_path, source, suffix):
    path = tmp_path / f"shader{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend="metal", format_output=False)


def test_metal_output_computes_the_values_of_the_source(tmp_path):
    metal = _metal(tmp_path, HLSL, ".hlsl")
    compile_where_available(tmp_path, metal)
    buffers = [("f", [0.0] * len(VALUES)), ("I", [4, 3])]
    assert kernel_values(tmp_path, metal, "vulkan", buffers, 1)[0] == VALUES


GLSL = """
#version 450
#extension GL_EXT_shader_explicit_arithmetic_types : require
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Matrices { mat3 m[]; };
layout(std140, binding = 1) uniform Block { ivec3 i; vec3 f; int k; };
void main() {
    mat3 b = m[0];
    f16mat3 a = f16mat3(b);
    vec3 x = b * i + f * a + a * f;
    m[1] = a * 2.0 + b * k + matrixCompMult(b, mat3(a * float16_t(3)));
    m[2] = mat3(x, x, x) / k;
}
"""


def test_a_literal_of_glsl_is_a_float(tmp_path):
    metal = _metal(tmp_path, GLSL, ".comp")
    compile_where_available(tmp_path, metal)
    assert "float3x3(a) * 2.0" in metal
    assert "a * half(3)" in metal


@pytest.mark.parametrize(
    ("statement", "expected"),
    [
        ("m = -3 * m;", "m = float(-3) * m;"),
        ("m *= k;", "m *= float(k);"),
        ("m = m * (k > 1);", "m = m * float(k > 1);"),
        ("v = m * ivec3(v);", "v = m * float3(int3(v));"),
        ("m = m * 0.5;", "m = m * 0.5;"),
    ],
)
def test_the_conversion_of_an_operand_is_written(tmp_path, statement, expected):
    source = f"""
shader Conversions {{
    vec3 apply(mat3 m, vec3 v, int k) {{ {statement} return m * v; }}
    compute {{ void main() {{ vec3 x = apply(mat3(1.0), vec3(1.0), 2); }} }}
}}
"""
    metal = _metal(tmp_path, source, ".cgl")
    compile_where_available(tmp_path, metal)
    assert expected in metal
