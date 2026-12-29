"""A local structure can be passed to a function as an array of another type, whatever its members are."""

import struct

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

WORDS = [0x04030281, 0xF4F3F2F1, 0x11223344, 0xDEADBEEF, 0x55667788]
# The members, how the kernel fills them, and which word each four bytes hold: None for padding.
STRUCTURES = {
    "array-and-scalar": (
        "uint words[2]; uint extra;",
        "b.words[0] = w[0]; b.words[1] = w[1]; b.extra = w[2];",
        [0, 1, 2],
    ),
    "padding-for-alignment": (
        "uint tag; uint2 words[2];",
        "b.tag = w[0]; b.words[0] = uint2(w[1], w[2]); b.words[1] = uint2(w[3], w[4]);",
        [0, None, 1, 2, 3, 4],
    ),
    "vector-of-three": (
        "uint3 words;",
        "b.words = uint3(w[0], w[1], w[2]);",
        [0, 1, 2],
    ),
    "narrow-members": (
        "ushort words[2];",
        "b.words[0] = ushort(w[0]); b.words[1] = ushort(w[0] >> 16);",
        [0],
    ),
    "bytes-and-a-word": (
        "uint8_t bytes[12]; uint tag;",
        "for (int i = 0; i < 12; i++) b.bytes[i] = uint8_t(w[i / 4] >> (8 * (i % 4))); b.tag = w[3];",
        [0, 1, 2, 3],
    ),
}
KERNEL = """
#include <metal_stdlib>
using namespace metal;
struct Block {{ {members} }};
inline uint item(const thread {view}* values, uint i) {{ return {read}; }}
kernel void k(const device uint* w [[buffer(0)]], device uint* o [[buffer(1)]],
              uint g [[thread_position_in_grid]]) {{
  Block b;
  {fill}
  o[g] = item((const thread {view}*)&b, g);
}}
"""


@pytest.mark.parametrize("structure", STRUCTURES)
@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_bytes_of_a_structure(tmp_path, target, structure):
    members, fill, layout = STRUCTURES[structure]
    source = KERNEL.format(
        members=members, fill=fill, view="uint8_t", read="uint(values[i])"
    )
    count = 4 * len(layout)
    values = kernel_values(
        tmp_path, source, target, [("I", WORDS), ("I", [0] * count)], count
    )[1]
    for position, word in enumerate(layout):
        if word is not None:
            found = values[4 * position : 4 * position + 4]
            assert found == list(struct.pack("<I", WORDS[word]))


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_long_integers_of_a_structure(tmp_path, target):
    source = KERNEL.format(
        members="uint words[4];",
        fill="for (int i = 0; i < 4; i++) b.words[i] = w[i];",
        view="uint64_t",
        read="uint(values[i]) + uint(values[i] >> 32) * 3",
    )
    values = kernel_values(tmp_path, source, target, [("I", WORDS), ("I", [0, 0])], 2)[
        1
    ]
    assert values == [
        (WORDS[0] + 3 * WORDS[1]) % 2**32,
        (WORDS[2] + 3 * WORDS[3]) % 2**32,
    ]
