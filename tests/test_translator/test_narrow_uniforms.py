"""Uniform blocks with 8- and 16-bit members, half matrices, constant buffers of one value, and flags in blocks.

SPIR-V and WGSL output declared such a member with 32 bits, so every member after it came from the wrong bytes of the
host's buffer. The hosts' bytes here are packed at the offsets of glslang and slangc.
"""

import struct

import pytest

import crosstl
from tests.test_translator.test_memory_views import _results

SLANG_MAIN = '[shader("compute")][numthreads(1, 1, 1)] void main() '

BLOCK = (
    """struct P { half2 a; int16_t b; uint8_t c; float d; };
cbuffer U { half h; int16_t i; uint8_t u; int8_t s; half3 v; float f; half2x2 m; P p[2]; uint16_t3 w; };
RWStructuredBuffer<float> o;
"""
    + SLANG_MAIN
    + """{
    o[0] = h; o[1] = i; o[2] = u; o[3] = s; o[4] = v.z; o[5] = f; o[6] = m[1][0]; o[7] = w.y;
    P q = p[int(f)]; o[8] = q.a.y; o[9] = q.b; o[10] = q.c; o[11] = q.d; o[12] = v[int(f)];
}"""
)

GLSL = """#version 450
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
layout(local_size_x = 1) in;
layout(std140, binding = 0) uniform U { float16_t a; float16_t b; int16_t c; f16vec2 d; float e; };
layout(std430, binding = 1) buffer O { float o[]; };
void main() { o[0] = float(a); o[1] = float(b); o[2] = float(c); o[3] = float(d.y); o[4] = e; }
"""


def _words(size, *fields):
    """``size`` bytes as words, with each ``(offset, format, values)`` packed in place."""
    data = bytearray(size)
    for offset, layout, *values in fields:
        struct.pack_into(f"<{layout}", data, offset, *values)
    return list(struct.unpack(f"<{size // 4}I", data))


def _floats(words, count):
    return list(struct.unpack(f"<{count}f", struct.pack(f"<{count}I", *words[:count])))


@pytest.mark.parametrize("target", ["vulkan", "wgsl", "slang"])
def test_narrow_members_are_read_at_their_offsets(tmp_path, target):
    block = _words(
        256,
        (0, "ehBb", 1.5, -7, 200, -3),
        (8, "3e", 1.0, 2.5, 4.0),
        (16, "f", 1.0),
        (32, "2e", 1.0, 2.0),
        (48, "2e", 8.0, 9.0),
        (64, "2ehBxf", 1.0, 2.0, 3, 4, 5.0),
        (80, "2ehBxf", 1.25, 2.25, -30, 40, 50.5),
        (96, "3H", 6, 60000, 8),
    )
    found = _results(tmp_path, target, BLOCK, ".slang", [block, [0] * 64])
    assert _floats(found[1], 13) == [
        *(1.5, -7, 200, -3, 4.0, 1.0, 2.0, 60000),
        *(2.25, -30, 40, 50.5, 2.5),
    ]


@pytest.mark.parametrize("target", ["vulkan", "wgsl", "slang"])
def test_glsl_half_members_are_read_at_their_offsets(tmp_path, target):
    block = _words(64, (0, "2ehxx2ef", 1.5, 2.5, -4, 3.0, 5.5, 6.25))
    found = _results(tmp_path, target, GLSL, ".comp", [block, [0] * 64])
    assert _floats(found[1], 5) == [1.5, 2.5, -4, 5.5, 6.25]


@pytest.mark.parametrize("target", ["vulkan", "wgsl", "slang"])
def test_constant_buffers_of_one_value_and_of_narrow_structures(tmp_path, target):
    source = (
        """struct P { half2 a; int16_t b; float d; };
ConstantBuffer<P> cb; ConstantBuffer<float> one; ConstantBuffer<int4> four; ConstantBuffer<half2> pair;
RWStructuredBuffer<float> o;
float read(P p) { return p.b; }
"""
        + SLANG_MAIN
        + "{ float k = one; o[0] = read(cb); o[1] = k; o[2] = four.z; o[3] = pair.y; o[4] = cb.d; }"
    )
    blocks = [
        _words(256, (0, "2ehxxf", 1.0, 2.0, -9, 7.5)),
        _words(256, (0, "f", 3.25)),
        _words(256, (0, "4i", 1, 2, -3, 4)),
        _words(256, (0, "2e", 1.0, 6.5)),
        [0] * 64,
    ]
    found = _results(tmp_path, target, source, ".slang", blocks)
    assert _floats(found[4], 5) == [-9, 3.25, -3, 6.5, 7.5]


def test_an_array_of_narrow_constant_buffers_is_read_from_words(tmp_path):
    path = tmp_path / "blocks.slang"
    path.write_text(
        "struct P { half2 a; float d; }; ConstantBuffer<P> cb[2]; RWStructuredBuffer<float> o;"
        + SLANG_MAIN
        + "{ o[0] = cb[1].a.y; }"
    )
    code = crosstl.translate(str(path), backend="crossgl", format_output=False)
    assert "ConstantBuffer<P> cb[2]" in code
    code = crosstl.translate(str(path), backend="vulkan", format_output=False)
    assert '"cb_block_words' in code


def test_a_local_name_hides_the_block_member(tmp_path):
    path = tmp_path / "hidden.slang"
    path.write_text(
        "cbuffer U { half h; }; RWStructuredBuffer<float> o;"
        + SLANG_MAIN
        + "{ o[0] = h; float h = 2; o[1] = h; }"
    )
    code = crosstl.translate(str(path), backend="wgsl", format_output=False)
    assert code.count("U_words[") == 1


def test_hlsl_half_without_16_bit_types_stays_32_bits(tmp_path):
    path = tmp_path / "half.hlsl"
    path.write_text(
        "cbuffer U { half h; float f; }; RWStructuredBuffer<float> o;"
        "[numthreads(1, 1, 1)] void main() { o[0] = h + f; }"
    )
    code = crosstl.translate(str(path), backend="vulkan", format_output=False)
    assert "U_words" not in code


def test_any_nonzero_flag_is_true_in_spirv_blocks(tmp_path):
    source = (
        """cbuffer C { bool a; bool b; bool2 v; }; struct S { bool x; int y; };
RWStructuredBuffer<int> o; RWStructuredBuffer<S> s;
"""
        + SLANG_MAIN
        + """{ o[0] = a == b; o[1] = int(a) + int(b); o[2] = v.x == v.y; o[3] = s[1].x == b; o[4] = int(s[1].x);
    s[2].x = a; bool z = a; o[5] = z != true; }"""
    )
    flags = [4, 9, 0, 3] + [0] * 60
    held = [0, 0, 7, 1] + [0] * 60
    found = _results(tmp_path, "vulkan", source, ".slang", [flags, [0] * 64, held])
    assert found[1][:6] == [1, 2, 0, 1, 1, 0]
    assert found[2][4] == 1
