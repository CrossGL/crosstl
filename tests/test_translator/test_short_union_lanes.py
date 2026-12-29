"""The CUDA importer spells integer and half fields as i8, u8, i16, u16 and f16."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

TARGETS = ("vulkan", "wgsl", "slang", "directx", "opengl")
INTEGERS = """
union Bits {
    unsigned raw;
    unsigned short halves[2];
    short signed_halves[2];
    unsigned char bytes[4];
    signed char signed_bytes[4];
};
struct Pair { Bits word; unsigned tag; };
__global__ void change(unsigned *out) {
    unsigned i = threadIdx.x;
    unsigned base = i * 8u;
    Pair p;
    p.word.raw = out[base];
    p.tag = out[base + 1];
    p.word.halves[(i + 1u) & 1u] = 0xc0deu;
    p.word.bytes[i & 3u] = 0xf0u;
    out[base] = p.word.raw;
    out[base + 1] = p.tag;
    out[base + 2] = p.word.halves[0];
    out[base + 3] = (unsigned)(int)p.word.signed_bytes[i & 3u];
    out[base + 4] = (unsigned)(int)p.word.signed_halves[(i + 1u) & 1u];
    out[base + 5] = p.word.bytes[(i + 1u) & 3u];
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_integer_array_views_of_a_nested_union(tmp_path, target):
    # Each invocation replaces a halfword followed by one byte. Two writes
    # overlap, two do not. Keep the last two words of each record untouched.
    inputs, expected = [], []
    for i in range(4):
        word = 0x12345678 + i * 0x11111111
        inputs.extend([word, 907 + i, 1, 2, 3, 4, 11, 13])
        raw = bytearray(word.to_bytes(4, "little"))
        j = 2 * ((i + 1) & 1)
        raw[j : j + 2] = b"\xde\xc0"
        raw[i] = 0xF0
        signed_half = int.from_bytes(raw[j : j + 2], "little", signed=True)
        expected.extend(
            [
                int.from_bytes(raw, "little"),
                907 + i,
                int.from_bytes(raw[:2], "little"),
                0xFFFFFFF0,
                signed_half & 0xFFFFFFFF,
                raw[(i + 1) & 3],
                11,
                13,
            ]
        )
    (result,) = kernel_values(
        tmp_path,
        INTEGERS,
        target,
        [("I", inputs)],
        1,
        suffix=".cu",
        source_options={"threadgroup_size": [4, 1, 1]},
    )
    assert list(result) == expected


@pytest.mark.parametrize("target", TARGETS)
def test_half_array_updates_one_lane_at_a_time(tmp_path, target):
    source = """
    #include <cuda_fp16.h>
    union Bits { unsigned raw; half values[2]; };
    __global__ void change(unsigned *out) {
        Bits b;
        b.raw = out[0];
        b.values[1] = (half)1.5f;
        out[0] = b.raw;
        b.values[0] = (half)((float)b.values[0] + (float)b.values[1]);
        out[1] = b.raw;
    }
    """
    (result,) = kernel_values(
        tmp_path,
        source,
        target,
        [("I", [0xAAAAC000, 11, 13])],
        1,
        suffix=".cu",
        source_options={"threadgroup_size": [1, 1, 1]},
    )
    # Low half starts at -2. The high half becomes 1.5, then the low half becomes -0.5.
    assert list(result) == [0x3E00C000, 0x3E00B800, 13]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "layout, placement, reason",
    [
        ("4, 4, little_endian", "0, 4", "member-layout-missing"),
        ("4, 4, little_endian", "1, 4, 2", "member-offset-unsupported"),
        ("4, 4, little_endian", "0, 2, 2", "member-size-mismatch"),
        ("4, 4, little_endian", "0, 4, 3", "member-alignment-unsupported"),
        ("4, 8, little_endian", "0, 4, 2", "aggregate-alignment-unsupported"),
        ("4, 4, big_endian", "0, 4, 2", "byte-order-unsupported"),
    ],
)
def test_a_lane_access_cannot_hide_an_invalid_layout(
    tmp_path, target, layout, placement, reason
):
    source = tmp_path / "bad.cgl"
    source.write_text("""
        @union_layout(LAYOUT, cuda) struct Bits {
            @union_member_layout(0, 4, 4) u32 raw;
            @union_member_layout(PLACEMENT) array<u16, 2> halves;
        };
        @compute @workgroup_size(1, 1, 1)
        fn k(@group(0) @binding(0) var<storage, read_write> out: array<u32>) {
            var b: Bits;
            b.raw = out[0];
            out[0] = b.halves[0];
        }
    """.replace("LAYOUT", layout).replace("PLACEMENT", placement))
    with pytest.raises(ValueError, match="union 'Bits'") as error:
        crosstl.translate(str(source), backend=target, format_output=False)
    assert error.value.reason == reason


@pytest.mark.parametrize("target", TARGETS)
def test_half_lane_copies_transfer_all_bits_in_both_directions(tmp_path, target):
    source = """
    #include <cuda_fp16.h>
    union Input { unsigned raw; half values[2]; };
    union Output { unsigned word; half samples[2]; };
    struct Pair { Input a; Output b; };
    __global__ void copy_bits(unsigned *out) {
        unsigned i = threadIdx.x;
        Pair pair;
        pair.a.raw = out[2u*i];
        pair.b.word = out[2u*i + 1u];
        pair.b.samples[(i >> 1u) & 1u] = pair.a.values[i & 1u];
        pair.a.values[1] = pair.a.values[0];
        out[2u*i] = pair.a.raw;
        out[2u*i + 1u] = pair.b.word;
    }
    """
    # Signaling and quiet NaNs of both signs, signed zero, a subnormal and infinity.
    patterns = (0x7C01, 0xFE88, 0xFC01, 0x7EFF, 0x8000, 0x0000, 0x0001, 0xFC00)
    inputs, expected = [], []
    for i, bits in enumerate(patterns):
        lo, hi = (0x3555, bits) if i & 1 else (bits, 0x3555)
        inputs.extend([lo | (hi << 16), 0x12345678])
        copied = (bits << 16) | 0x5678 if i & 2 else 0x12340000 | bits
        expected.extend([lo | (lo << 16), copied])
    (result,) = kernel_values(
        tmp_path,
        source,
        target,
        [("I", [*inputs, 11, 13])],
        1,
        suffix=".cu",
        source_options={"threadgroup_size": [len(patterns), 1, 1]},
    )
    assert list(result) == [*expected, 11, 13]
