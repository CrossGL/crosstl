"""Constant buffers with 8- and 16-bit members have the bytes of the source in every target, OpenGL included."""

import struct

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

TARGETS = [target for target in VALUE_TARGETS if target != "rust"]
# Each half of the buffer has a value of its own: byte 2k holds the half 1 + k / 4.
HALVES = [1 + k / 4 for k in range(256)]
WORDS = list(struct.unpack("<128I", struct.pack("<256e", *HALVES)))


def _half_at(byte):
    return HALVES[byte // 2]


def _bits_at(byte):
    return struct.unpack("<H", struct.pack("<e", _half_at(byte)))[0]


def _values(tmp_path, source, target, suffix, count):
    return kernel_values(
        tmp_path,
        source,
        target,
        [("I", WORDS), ("f", [0.0] * count)],
        1,
        suffix=suffix,
        dx_layout=target == "directx",
    )[1]


HLSL = """struct In { uint16_t2 q; float16_t w; };
cbuffer C : register(b0) {
    float16_t a; float16_t b; float c; float16_t3 v; int16_t i;
    In s[2]; float16_t2 pairs[2]; uint tail;
    float16_t2x3 m; row_major float16_t2x3 r;
};
RWStructuredBuffer<float> o : register(u1);
[numthreads(1, 1, 1)] void main() {
    o[0] = a; o[1] = b; o[2] = asuint(c) & 0xffff; o[3] = v.z; o[4] = i;
    o[5] = s[1].q.y; o[6] = s[1].w; o[7] = pairs[1].y; o[8] = tail >> 16;
    o[9] = m[1][2]; o[10] = r[1][2]; o[11] = m[0][1]; o[12] = r[0][1];
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_hlsl_packing(tmp_path, target):
    # s starts at register 1 with one register for each element, pairs at 3, tail follows pairs[1].
    assert _values(tmp_path, HLSL, target, ".hlsl", 13) == [
        _half_at(0),
        _half_at(2),
        _bits_at(4),
        _half_at(12),
        _bits_at(14),
        _bits_at(34),
        _half_at(36),
        _half_at(66),
        _bits_at(70),
        # Three columns of two halves, then two rows of three.
        _half_at(80 + 2 * 16 + 2),
        _half_at(128 + 16 + 4),
        _half_at(80 + 16),
        _half_at(128 + 2),
    ]


HELD = """struct T { float16_t4 a; float16_t4 b; float3 c; float16_t d; };
ConstantBuffer<T> k : register(b0);
RWStructuredBuffer<float> o : register(u1);
[numthreads(1, 1, 1)] void main() {
    o[0] = k.a.y; o[1] = k.b.z; o[2] = asuint(k.c.x) & 0xffff; o[3] = k.d;
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_a_constant_buffer_of_a_structure(tmp_path, target):
    assert _values(tmp_path, HELD, target, ".hlsl", 4) == [
        _half_at(2),
        _half_at(12),
        _bits_at(16),
        _half_at(28),
    ]


METAL = """#include <metal_stdlib>
using namespace metal;
struct P { half a; half b; uint c; half3 v; short i; half2x2 m; uchar4 col; char low; uchar high; };
kernel void f(constant P& p [[buffer(0)]], device float* o [[buffer(1)]]) {
    o[0] = p.a; o[1] = p.b; o[2] = p.c >> 16; o[3] = p.v.z; o[4] = p.i;
    o[5] = p.m[1][0]; o[6] = p.col.z; o[7] = p.col.w; o[8] = p.low; o[9] = p.high;
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_metal_packing(tmp_path, target):
    signed = _bits_at(32) & 0xFF
    assert _values(tmp_path, METAL, target, ".metal", 10) == [
        _half_at(0),
        _half_at(2),
        _bits_at(6),
        _half_at(12),
        _bits_at(16),
        _half_at(24),
        _bits_at(30) & 0xFF,
        _bits_at(30) >> 8,
        signed - 256 if signed > 127 else signed,
        _bits_at(32) >> 8,
    ]


GLSL = """#version 450
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
layout(local_size_x = 1) in;
layout(std140, binding = 0) uniform T {
    f16vec4 a; f16vec4 b; uvec4 c; float16_t d[2]; f16mat2 m; u16vec2 e;
};
layout(std430, binding = 1) buffer O { float o[]; };
void main() {
    o[0] = float(a.y); o[1] = float(b.z); o[2] = float(c.x & 0xffffu); o[3] = float(d[1]);
    o[4] = float(m[1].y); o[5] = float(e.y);
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_std140(tmp_path, target):
    assert _values(tmp_path, GLSL, target, ".comp", 6) == [
        _half_at(2),
        _half_at(12),
        _bits_at(16),
        _half_at(48),
        _half_at(82),
        _bits_at(98),
    ]


CROSSGL = """shader S {
    cbuffer K { half4 a; half4 b; uint c; int16 d; };
    RWStructuredBuffer<float> o;
    compute {
        @ numthreads(1, 1, 1)
        void main() {
            o[0] = float(a.y);
            o[1] = float(b.z);
            o[2] = float(c & 65535u);
            o[3] = float(int(d));
        }
    }
}
"""


def test_a_block_without_a_layout_is_std140(tmp_path):
    path = tmp_path / "block.cgl"
    path.write_text(CROSSGL)
    code = " ".join(crosstl.translate(str(path), backend="opengl").split())
    assert "uvec4 crossgl_cbuffer_registers[2];" in code
    assert "c = crossgl_cbuffer_registers[1].x;" in code
    assert "d = bitfieldExtract(int(crossgl_cbuffer_registers[1].y), 0, 16);" in code


FRAGMENT = """cbuffer C : register(b0) { uint16_t a; int16_t b; float16_t2 h; float4 t; };
float4 main(float4 p : SV_Position) : SV_Target { return t * a + b * h.y; }
"""


@pytest.mark.parametrize(
    "target, value",
    [
        ("webgl", "(int(crossgl_cbuffer_registers[0].x) >> 16u)"),
        ("gles", "bitfieldExtract(int(crossgl_cbuffer_registers[0].x), 16, 16)"),
    ],
)
def test_integers_are_read_without_bitfield_functions_in_webgl(tmp_path, target, value):
    path = tmp_path / "fragment.hlsl"
    path.write_text(FRAGMENT)
    code = crosstl.translate(str(path), backend=target)
    assert f"b = {value};" in code
    if validators.available("glsl"):
        verdict = validators.validate("glsl", code, "fragment")
        assert verdict.accepted, verdict.log


def test_packoffset_is_not_written_where_dxc_refuses_it(tmp_path):
    path = tmp_path / "block.hlsl"
    path.write_text(
        "cbuffer C : register(b0) { [[vk::offset(8)]] float16_t4 a; [[vk::offset(32)]] float b; };\n"
        "float4 main() : SV_Target { return a + b; }\n"
    )
    code = crosstl.translate(str(path), backend="directx")
    assert "packoffset(c0.z)" not in code
    if validators.available("hlsl"):
        verdict = validators.validate("hlsl", code, "fragment")
        assert verdict.accepted, verdict.log
