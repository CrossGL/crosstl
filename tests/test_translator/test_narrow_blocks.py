"""GLSL storage blocks with 8- and 16-bit members under ``narrow_buffer_layout="source"``: the bytes stay in place."""

import random
import re

import pytest

import crosstl
from crosstl.translator.semantics.structured_layouts import (
    StructuredLayoutUnsupportedError,
)
from tests.kernel_value_helpers import kernel_values, run_code

HEADER = """#version 460
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_16bit_storage : require
layout(local_size_x = 1) in;
"""

# Members, arrays of structures and a runtime array of bytes.
MEMBERS = """
struct S { uint8_t x; u8vec3 y; int8_t z; };
layout(std430, binding = 0) buffer B { uint8_t a; uint8_t b; S s[2]; uint8_t d[]; } b;
layout(std430, binding = 1) buffer O { float o[]; };
void main() {
    o[0] = float(b.a) + 10.0 * float(b.b);
    o[1] = float(b.s[1].y.z);
    o[2] = float(b.s[0].z);
    o[3] = float(b.d[1]);
    o[4] = float(b.d.length());
    b.d[0] = uint8_t(7);
    b.s[1].y = u8vec3(1, 2, 3);
    b.s[0].z = int8_t(-3);
}
"""

# A block without a name, 16-bit matrices in both orders and a std140 block.
MATRICES = """
struct S { uint16_t x; u8vec3 y; float z; };
layout(std430, binding = 0) buffer B {
    uint16_t a; uint8_t b; S s[2]; layout(row_major) f16mat2x3 m; f16mat2x3 n; uint16_t d[];
};
layout(std140, binding = 1) buffer C { uint16_t e[3]; u8vec2 f; } c;
layout(binding = 2) buffer O { float o[]; };
void main() {
    o[0] = float(a) + float(s[1].y.z) + float(d.length()) + float(d[2]);
    o[1] = float(m[1][2]);
    o[2] = float(n[1][2]);
    c.e[2] = uint16_t(o[0]);
    c.f = u8vec2(1, 2);
    a += uint16_t(3);
}
"""

ARRAY_OF_BLOCKS = """
layout(std430, binding = 0) buffer B { uint16_t a; uint16_t d[]; } bs[2];
layout(binding = 2) buffer O { float o[]; };
void main() {
    uint k = uint(o[7]);
    o[0] = float(bs[1].a) + float(bs[0].d[2]);
    o[1] = float(bs[k + 1].d[k + 3]);
    o[2] = float(bs[1].d.length());
    bs[k].d[k + 1] = uint16_t(9);
}
"""

STEPS = """
struct S { uint16_t x; u8vec3 y; f16vec2 h; };
layout(std430, binding = 0) buffer B { uint16_t a; uint8_t b; int8_t e; S s[2]; uvec3 v; } b;
layout(binding = 1) buffer O { float o[]; };
void main() {
    b.a++;
    --b.b;
    b.e -= int8_t(3);
    b.s[1].y.x += uint8_t(3);
    b.s[0].y.z--;
    b.s[1].x -= uint16_t(2);
    o[0] = float(b.s[0].x++);
    b.s[0].y += u8vec3(1);
    b.v.y++;
    o[1] = float(--b.s[0].y.x);
}
"""

# Names that hide the block, structures passed by value, bytes passed by reference and 64-bit members.
CALLS = """
struct S { uint16_t x; u8vec3 y; f16vec2 h; };
layout(std430, binding = 0) buffer B {
    uint16_t a; uint8_t b; S s[2]; int64_t q; double w; uvec3 v; uint8_t d[][3];
} b;
layout(std430, binding = 1) readonly buffer C { float16_t p; i8vec4 r; uint n; } c;
layout(binding = 2) buffer O { float o[]; };
S twice(S s) { uint b = 2u; s.x *= uint16_t(b); return s; }
void put(inout uint8_t x, uint8_t y) { x += y; }
void main() {
    S s = b.s[1];
    s = twice(s);
    b.s[0] = s;
    put(b.d[1][2], uint8_t(5));
    b.v.yz = uvec2(8, 9);
    b.q = 0x100000005l;
    b.w = 2.5lf;
    o[0] = float(c.r.y);
    o[1] = float(c.n % 100u);
    o[2] = float(b.d.length());
    uint k = uint(o[7]);
    o[3] = float(b.d[k + 2][k + 1]);
    atomicAdd(b.v.x, 3u);
    o[4] = float(b.s.length());
}
"""

WORD_TARGETS = ("vulkan", "opengl", "wgsl")
ALL_TARGETS = (*WORD_TARGETS, "directx", "slang")


def _words(count):
    # No byte above 60: every half and every float these bytes spell is a finite number.
    choose = random.Random(3).randrange
    return [
        sum(choose(1, 60) << shift for shift in (0, 8, 16, 24)) for _ in range(count)
    ]


@pytest.mark.parametrize(
    "source, blocks, target",
    [
        *((MEMBERS, 1, target) for target in ALL_TARGETS),
        *((STEPS, 1, target) for target in ALL_TARGETS),
        *((MATRICES, 2, target) for target in WORD_TARGETS),
        *((ARRAY_OF_BLOCKS, 2, target) for target in WORD_TARGETS),
        *((CALLS, 2, target) for target in ("vulkan", "opengl")),
    ],
)
def test_a_block_keeps_its_bytes(tmp_path, source, blocks, target):
    buffers = [("I", _words(24)) for _ in range(blocks)] + [("f", [0.0] * 24)]
    expected = run_code(tmp_path, "glsl", HEADER + source, buffers, 1)
    values = kernel_values(
        tmp_path,
        HEADER + source,
        target,
        buffers,
        1,
        suffix=".comp",
        dx_layout=target == "directx",
        narrow_buffer_layout="source",
    )
    assert values == expected


def _translate(tmp_path, source, target, suffix=".comp", **options):
    path = tmp_path / f"shader{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False, **options)


def test_a_block_is_words_only_when_asked(tmp_path):
    kept = _translate(tmp_path, HEADER + MEMBERS, "wgsl", narrow_buffer_layout="source")
    widened = _translate(tmp_path, HEADER + MEMBERS, "wgsl")
    assert re.search(r"var<storage, \w+> b *: array<(atomic<)?u32>", kept)
    assert "struct B" not in kept
    assert "struct B" in widened


def test_a_block_that_cannot_keep_its_bytes_is_refused(tmp_path):
    source = """
    struct S { uint8_t x; bvec2 y; };
    layout(std430, binding = 0) buffer B { uint8_t a; dmat2 m; S s[]; } b;
    void main() { b.a = uint8_t(b.s[0].x); b.m[0][0] = 1.0lf; }
    """
    with pytest.raises(StructuredLayoutUnsupportedError):
        _translate(tmp_path, HEADER + source, "wgsl", narrow_buffer_layout="source")


SWIZZLES = """struct S { uint16_t4 b; uint4 d; int16_t4 e; int4 f; };
RWStructuredBuffer<S> s : register(u1);
RWStructuredBuffer<float> o : register(u2);
[numthreads(1, 1, 1)] void main() {
    uint16_t2 b = s[0].b.yz; uint2 d = s[0].d.yz; int2 f = s[0].f.yz; int16_t2 e = s[0].e.yz;
    o[0] = b.x; o[1] = b.y; o[2] = d.x; o[3] = d.y;
    o[4] = e.x; o[5] = e.y; o[6] = f.x; o[7] = f.y;
    s[1].d.zy = uint2(3, 4);
    s[1].b.zy = uint16_t2(3, 4);
}
"""


@pytest.mark.parametrize("target", ALL_TARGETS)
def test_swizzles_of_two_widths_have_helpers_of_their_own(tmp_path, target):
    first = [2 << 16 | 1, 4 << 16 | 3, 5, 6, 7, 8, 10 << 16 | 9, 12 << 16 | 11]
    words = [*first, 13, 14, 15, 16, *[0] * 12]
    values = kernel_values(
        tmp_path,
        SWIZZLES,
        target,
        [("I", words), ("f", [0.0] * 8)],
        1,
        suffix=".hlsl",
        dx_layout=target == "directx",
        narrow_buffer_layout="source",
    )
    assert values[1] == [2, 3, 6, 7, 10, 11, 14, 15]
    assert values[0][12:] == [4 << 16, 3, 0, 4, 3, *[0] * 7]
