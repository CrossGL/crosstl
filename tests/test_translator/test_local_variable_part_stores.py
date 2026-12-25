"""Stores through a pointer to a narrower type write their bytes of the local variable, and no others."""

import struct

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

SOURCE = """
#include <metal_stdlib>
using namespace metal;
kernel void f(device const uint* in [[buffer(0)]], device int* out [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
    uint word = in[0];
    float number = as_type<float>(in[1]);
    uint2 pair = uint2(in[2], in[3]);
    ulong wide = in[4];
    thread uchar* bytes = (thread uchar*)&word;
    thread short* halves = (thread short*)&number;
    thread ushort* shorts = (thread ushort*)&pair;
    thread char* parts = (thread char*)&wide;
    bytes[0] = 7;
    bytes[3] = 9;
    halves[0] = -3;
    halves[1] = 4;
    shorts[0] = 11;
    shorts[2] = 13;
    shorts[3] += 2;
    parts[0] = -2;
    parts[5] = 3;
    out[0] = int(word);
    out[1] = as_type<int>(number);
    out[2] = int(pair.x);
    out[3] = int(pair.y);
    out[4] = int(wide);
    out[5] = int(wide >> 32);
}
"""


@pytest.mark.parametrize("target", [t for t in VALUE_TARGETS if t != "wgsl"])
def test_stores_through_a_narrower_pointer(tmp_path, target):
    words = [0x12345678, 0x40490FDB, 0xDEADBEEF, 77, 0x01020305]
    memory = bytearray(struct.pack("<5I4x", *words))
    for at, layout, value in (
        (0, "<B", 7),
        (3, "<B", 9),
        (4, "<h", -3),
        (6, "<h", 4),
        (8, "<H", 11),
        (12, "<H", 13),
        (14, "<H", 2),
        (16, "<b", -2),
        (21, "<b", 3),
    ):
        struct.pack_into(layout, memory, at, value)
    _in, out = kernel_values(
        tmp_path, SOURCE, target, [("I", words), ("i", [0] * 6)], 1
    )
    assert out == list(struct.unpack("<6i", memory))
