"""Metal unions in HLSL and GLSL buffers: their members, their size and the members beside them.

HLSL and GLSL have no unions, so a union is stored as its words (:mod:`crosstl.translator.codegen.union_layout`) and
its members are read from them (:mod:`crosstl.translator.semantics.union_word_views`). The Metal layout of a buffer
that holds one is reproduced from those words (:mod:`crosstl.translator.semantics.structured_layouts`).
"""

from __future__ import annotations

import struct

import pytest

import crosstl
from crosstl.translator.semantics.structured_layouts import (
    StructuredLayoutUnsupportedError,
)
from tests.test_translator.test_slang_value_resizes import run_compute, run_tool
from tools.coverage import execution, validators

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
TARGETS = [("directx", "hlsl"), ("opengl", "glsl")]


def translate(tmp_path, body, target):
    path = tmp_path / "program.metal"
    path.write_text(HEADER + body, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


def run(tmp_path, body, target, compiler, buffers):
    code = translate(tmp_path, body, target)
    if not (
        validators.available(compiler)
        and validators.command("spirv-as")
        and validators.command("spirv-dis")
    ):
        pytest.skip(f"no compiler for {compiler} is installed")
    assembly = execution.as_spirv(compiler, code)
    assert assembly, code
    (tmp_path / "program.spvasm").write_text(assembly, encoding="utf-8")
    binary = tmp_path / "program.spv"
    run_tool(["spirv-as", str(tmp_path / "program.spvasm"), "-o", str(binary)])
    return run_compute(tmp_path, binary, buffers)


def bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def halves(low, high):
    return struct.unpack("<I", struct.pack("<ee", low, high))[0]


# Bytes: id 0, pos 16, sphere 32, uv 48, stride 64. HLSL and GLSL would place the union at byte 16 and 32.
CHUNKS = """
struct Sphere {
    union {
        float4 data;
        float3 center;
        struct { float xyz[3]; float radius; };
        struct { packed_float3 origin; float size; } parts;
        struct { half4 low; ushort2 count; uchar4 flags; } narrow;
    };
};
struct Chunk { uint id; float3 pos; Sphere sphere; float2 uv; };
float reach(Sphere s) { return s.radius + s.center.x; }
kernel void k(device float* f [[buffer(0)]], device const Chunk* in [[buffer(1)]], device Chunk* out [[buffer(2)]],
              uint i [[thread_position_in_grid]]) {
    Chunk copy = in[i];
    copy.sphere.radius += 1.0f;
    out[i] = copy;
    out[i].sphere.xyz[(i + 1) % 3] = in[i].uv.y;
    f[4 * i] = reach(in[i].sphere);
    f[4 * i + 1] = in[i].sphere.parts.origin.z + in[i].sphere.xyz[i % 3];
    f[4 * i + 2] = float(in[i].sphere.narrow.count.y) + float(in[i].sphere.narrow.flags.w);
    f[4 * i + 3] = float(in[i].sphere.narrow.low.z);
}
"""


@pytest.mark.parametrize(("target", "compiler"), TARGETS)
def test_members_beside_a_union_keep_their_metal_bytes(tmp_path, target, compiler):
    def chunk(index):
        words = [0] * 16
        words[0] = 7 + index
        words[4:7] = [bits(value + index) for value in (1.0, 2.0, 3.0)]
        words[8] = bits(4.0 + index)
        words[9] = halves(1.5 + index, 2.5)
        words[10] = bits(5.0 + index)
        words[11] = bits(6.0 + index)
        words[12:14] = [bits(8.0 + index), bits(9.0 + index)]
        return words

    items = [chunk(0), chunk(1)]
    flat = [word for item in items for word in item]
    f, _in, out = run(
        tmp_path,
        CHUNKS,
        target,
        compiler,
        [("f", [0.0] * 8), ("I", flat * 4), ("I", [99] * 128)],
    )

    def number(word):
        return struct.unpack("<f", struct.pack("<I", word))[0]

    for index, item in enumerate(items):
        lanes = struct.unpack("<HH", struct.pack("<I", item[10]))
        third = number(item[8 + index % 3])
        assert f[4 * index : 4 * index + 4] == pytest.approx(
            [
                number(item[11]) + number(item[8]),
                number(item[10]) + third,
                float(lanes[1]) + (item[11] >> 24),
                1.5 + index,
            ]
        )
        wanted = list(item)
        wanted[11] = bits(number(item[11]) + 1.0)
        wanted[8 + (index + 1) % 3] = item[13]
        stored = out[16 * index : 16 * index + 16]
        used = [0, 4, 5, 6, 8, 9, 10, 11, 12, 13]
        assert [stored[word] for word in used] == [wanted[word] for word in used]


BLOCKS = """
#define ITEMS 4
typedef half real;
typedef half2 real2;
typedef struct {
    union { struct { real d; real m; }; real2 dm; };
    uint qs[ITEMS];
} block;
kernel void k(device float* f [[buffer(0)]], device block* blocks [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    f[i] = float(blocks[i].d) * 2.0f + float(blocks[i].m) + float(blocks[i].dm.y) + float(blocks[i].qs[i]);
    blocks[i].m = blocks[i].d;
    blocks[i].dm.x = 4.0h;
}
"""


@pytest.mark.parametrize(("target", "compiler"), TARGETS)
def test_members_of_an_aliased_type_are_read_from_the_words(tmp_path, target, compiler):
    blocks = [halves(1.5, 2.5), 10, 20, 30, 40, halves(3.0, -0.5), 50, 60, 70, 80]
    f, stored = run(
        tmp_path, BLOCKS, target, compiler, [("f", [0.0, 0.0]), ("I", blocks)]
    )
    assert f == [3.0 + 5.0 + 10.0, 6.0 - 1.0 + 60.0]
    assert stored == [halves(4.0, 1.5), *blocks[1:5], halves(4.0, 3.0), *blocks[6:]]


WORDS = """
union Word { uint word; float value; uchar4 bytes; };
struct Record { float a; Word w; float3 v; Word t[3]; };
kernel void k(device Word* words [[buffer(0)]], device Record* records [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
    records[i].t[i + 1].bytes.y = uchar(words[i].word);
    records[i].v = float3(records[i].w.value);
    words[i].value = records[i].a + float(records[i].t[i].bytes.z);
}
"""


@pytest.mark.parametrize(("target", "compiler"), TARGETS)
def test_a_part_of_one_word_is_stored_alone(tmp_path, target, compiler):
    record = [bits(1.0), bits(2.0), 0, 0, 0, 0, 0, 0, 0x44332211, 0x88776655, 5, 6]
    words, records = run(
        tmp_path, WORDS, target, compiler, [("I", [0xAB, 0xCD]), ("I", record * 2)]
    )
    assert words == [bits(1.0 + 0x33), bits(1.0 + 0x77)]
    for index, value in ((0, 0x8877AB55), (1, 0xCD05)):
        wanted = list(record)
        wanted[4:7] = [bits(2.0)] * 3
        wanted[9 + index] = value
        assert records[12 * index : 12 * index + 7] == wanted[:7]
        assert records[12 * index + 8 : 12 * index + 12] == wanted[8:]


def test_a_part_of_a_longer_union_is_refused_in_a_word_buffer(tmp_path):
    body = """
    union Pair { uint2 words; half4 lanes; };
    struct Record { float3 v; float w; Pair p; };
    kernel void k(device Record* records [[buffer(0)]], uint i [[thread_position_in_grid]]) {
        records[i].p.lanes.y = 1.0h;
    }
    """
    with pytest.raises(StructuredLayoutUnsupportedError, match="several values"):
        translate(tmp_path, body, "opengl")


CONSTANTS = """
union Word { uint word; float value; };
struct Settings { float a; Word w; float3 v; Word t[3]; };
kernel void k(constant Settings& s [[buffer(0)]], device float* f [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
    f[i] = s.w.value + s.t[1].value + s.v.x;
}
"""


@pytest.mark.parametrize(
    ("target", "compiler", "registers"),
    [
        ("directx", "hlsl", "__crossgl_s_block_registers"),
        ("opengl", "glsl", "crossgl_cbuffer_registers"),
    ],
)
def test_a_constant_buffer_places_a_union_as_its_words(
    tmp_path, target, compiler, registers
):
    code = translate(tmp_path, CONSTANTS, target)
    # Byte 4 for the word after the float, 16 for the vector and 32 for an array with no padding.
    assert f"s.w.CrossGLUnionStorage = {registers}[0].y;" in code
    assert f"{registers}[1].xyz" in code
    assert "+ 8)" in code
    if validators.available(compiler):
        verdict = validators.validate(compiler, code, "compute")
        assert verdict.accepted, verdict.log


SMALL = """
typedef half real;
typedef union { real number; ushort code; uchar2 bytes; } scale;
kernel void k(device float* f [[buffer(0)]], device uint* codes [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    scale s;
    s.code = ushort(codes[i]);
    f[i] = float(s.number);
    s.number = -2.0h;
    s.bytes.x = 1;
    codes[i] = s.code;
}
"""


@pytest.mark.parametrize(("target", "compiler"), TARGETS)
def test_a_union_of_two_bytes_is_one_16_bit_value(tmp_path, target, compiler):
    f, codes = run(
        tmp_path, SMALL, target, compiler, [("f", [0.0] * 2), ("I", [0x3C00, 0x4200])]
    )
    assert f == [1.0, 3.0]
    assert codes == [0xC001, 0xC001]


def test_a_named_member_of_an_unnamed_structure_has_a_layout(tmp_path):
    body = """
    union Pair { struct { float x; float y; } s; uint2 u; };
    kernel void k(device uint* o [[buffer(0)]]) { Pair p; p.s.y = 1.0f; o[0] = p.u.y; }
    """
    code = translate(tmp_path, body, "cgl")
    assert "@union_layout(8, 8, little_endian, metal)" in code
    assert "@union_member_layout(0, 8, 4)" in code
