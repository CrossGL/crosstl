"""Vectors of 8-, 16- and 64-bit integers and of half values in Rust output, which spirv-std's glam does not have."""

import crosstl
from tests.kernel_value_helpers import kernel_values

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"


def _translate(tmp_path, source, suffix):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend="rust", format_output=False)


def test_values_of_every_width(tmp_path):
    source = (
        HEADER
        + """kernel void k(device int* o [[buffer(0)]], device const short4* s [[buffer(1)]],
        device const long2* l [[buffer(2)]], device half4* h [[buffer(3)]]) {
    short4 a = s[0]; short4 b = max(a.wzyx, short4(2)) * short4(3); int j = o[0];
    o[1] = b.x; o[2] = b[j]; o[3] = (b >> short4(1)).z; b[j] = 77; o[4] = b.y;
    long2 m = l[0] * l[1] - long2(5);
    o[5] = int(m.x >> 32); o[6] = int(m.x); o[7] = all(m > long2(0)) ? 1 : 0;
    half4 g = h[0] * 2.0h + half4(1.0h); h[1] = clamp(g, 0.0h, 4.0h);
    o[8] = int(dot(g, g)); o[9] = int(length(g.xy) * 100.0h);
    uchar4 u = uchar4(uint4(255u, 256u, 3u, 4u)); u += uchar4(2); o[10] = u.x * 256 + u.y;
    o[11] = int(popcount(a.y)); }"""
    )
    buffers = [
        ("i", [1] + [0] * 11),
        ("h", [1, -2, 300, -4]),
        ("q", [3000000000, 7, 5, 9]),
        ("e", [0.5, 1.0, -2.0, 8.0] + [0.0] * 4),
    ]
    out, _shorts, _longs, halves = kernel_values(tmp_path, source, "rust", buffers, 1)
    product = 3000000000 * 5 - 5
    low = product & 0xFFFFFFFF
    assert out[1:8] == [6, 900, 3, 77, product >> 32, low, 1]
    assert out[8:12] == [2 * 2 + 3 * 3 + 3 * 3 + 17 * 17, 360, 258, 15]
    assert halves[4:] == [2.0, 3.0, 0.0, 4.0]


def test_a_program_defines_only_the_vectors_it_names(tmp_path):
    source = (
        "__global__ void k(short4* o, const longlong2* a) { o[0].x = (short)a[0].y; }"
    )
    code = _translate(tmp_path, source, ".cu")
    assert code.count("pub struct I16Vec4 {") == 1
    assert code.count("pub struct I64Vec2 {") == 1
    assert "U16Vec" not in code and "F16Vec" not in code


def test_programs_without_such_vectors_get_no_definition(tmp_path):
    source = "__global__ void k(float4* o, const int4* a) { o[0].x = (float)a[0].y; }"
    assert "pub struct" not in _translate(tmp_path, source, ".cu")


def test_half_vectors_of_hlsl_and_glsl(tmp_path):
    hlsl = """RWStructuredBuffer<float16_t2> o; [numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
        float16_t2 v = o[id.x]; o[id.x] = lerp(v, sqrt(abs(v)), (float16_t)0.5); }"""
    assert "F16Vec2::new(" in _translate(tmp_path, hlsl, ".hlsl")
    glsl = """#version 450
        #extension GL_EXT_shader_16bit_storage : require
        #extension GL_EXT_shader_explicit_arithmetic_types : require
        layout(std430, binding = 0) buffer B { i16vec2 v[]; } b;
        void main() { b.v[0] = min(b.v[1], i16vec2(int16_t(4))); }"""
    assert "I16Vec2::new(" in _translate(tmp_path, glsl, ".comp")


def test_vector_shifts_take_counts_of_another_integer_type(tmp_path):
    source = (
        HEADER
        + """kernel void k(device int4* q [[buffer(0)]], device uint4* o [[buffer(1)]]) {
    int c = q[1].x; uint d = o[1].y;
    o[0] = o[2] >> c; q[0] = q[2] >> d; q[3] = q[2] << o[1]; o[3] = o[2] << uint4(q[1]); }"""
    )
    buffers = [
        ("i", [0] * 4 + [2, 1, 0, 3] + [-8, -9, 10, 11] + [0] * 4),
        ("I", [0] * 4 + [1, 2, 3, 4] + [8, 2**32 - 1, 10, 11] + [0] * 4),
    ]
    signed, unsigned = kernel_values(tmp_path, source, "rust", buffers, 1, ".metal")
    assert signed[:4] == [-2, -3, 2, 2]
    assert signed[12:] == [-16, -36, 80, 176]
    assert unsigned[:4] == [2, 2**30 - 1, 2, 2]
    assert unsigned[12:] == [32, 2**32 - 2, 10, 88]


_MIXED_PRECISION = """
RWStructuredBuffer<float2> p : register(u0);
RWStructuredBuffer<int> ints : register(u1);
[numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
    float2 v = p[0];
    float16_t2 h = float16_t2(p[5]);
    p[1] = lerp(h, v, 0.5);
    p[2] = lerp(v, h, 0.5);
    p[3] = float2(max(h.x, v.x), min(v.y, h.y));
    float16_t2 pure = lerp(h, h, (float16_t)0.5);
    p[4] = pure;
    int16_t2 k = int16_t2(h);
    ints[0] = k.y;
    ints[1] = uint16_t(h.x);
    ints[2] = int(h.x);
}
"""


def test_mixed_builtin_results_use_the_promoted_width(tmp_path):
    code = _translate(tmp_path, _MIXED_PRECISION, ".hlsl")
    mixed = [line for line in code.splitlines() if "p[1" in line or "p[2" in line]
    assert len(mixed) == 2
    assert all(
        "Vec2::new(" in line and "as f16" not in line and "F16Vec2::new(" not in line
        for line in mixed
    )
    pure = next(line for line in code.splitlines() if "let pure:" in line)
    assert "F16Vec2::new(" in pure and "as f16" in pure
    assert "((h.y as f32) as i16)" in code
    assert "((h.x as f32) as u16)" in code


def test_mixed_half_vectors_preserve_low_bits_in_float_results(tmp_path):
    # Each mixed result lies between consecutive half values and must stay f32.
    v = [1.000244140625, -2.00048828125]
    half = [1.0, -2.0]
    p, ints = kernel_values(
        tmp_path,
        _MIXED_PRECISION,
        "rust",
        [("f", v + [0.0] * 8 + half), ("i", [0] * 3)],
        1,
        ".hlsl",
    )
    mixed = [(a + b) / 2 for a, b in zip(v, half)]
    assert p == v + mixed + mixed + v + half + half
    assert ints == [-2, 1, 1]
