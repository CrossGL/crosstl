"""MSL booleans in constant buffers, which take one byte each, read from the registers of HLSL constant buffers."""

import re
import struct

import crosstl
from tests.test_translator.test_nested_member_placement_registers import (
    _run_hlsl_on_vulkan,
)
from tools.coverage import validators

SOURCE = """#include <metal_stdlib>
using namespace metal;
struct Part { bool on; bool2 two; };
struct Params {
    bool2 flags; bool on; bool3 more; float a; bool many[5]; Part parts[3]; bool4 four[2]; float3 b;
};
kernel void k(constant Params& p [[buffer(0)]], device float* o [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
    uint r = 0;
    r |= p.flags.x ? 1u : 0u;
    r |= p.flags.y ? 2u : 0u;
    r |= p.on ? 4u : 0u;
    r |= p.more.x ? 8u : 0u;
    r |= p.more.z ? 16u : 0u;
    for (int j = 0; j < 5; ++j) { r |= p.many[j] ? (32u << j) : 0u; }
    for (int j = 0; j < 3; ++j) {
        r |= p.parts[j].on ? (1024u << j) : 0u;
        r |= p.parts[j].two.y ? (8192u << j) : 0u;
    }
    r |= p.four[0].x ? 65536u : 0u;
    r |= p.four[1].w ? 131072u : 0u;
    o[0] = float(r) + p.a + p.b.z;
}
"""
# The byte of each boolean that sets a bit of the result, by MSL's sizes and alignments.
BYTES = [0, 1, 2, 4, 6, 12, 13, 14, 15, 16, 18, 22, 26, 21, 25, 29, 32, 39]


def translate(tmp_path):
    path = tmp_path / "program.metal"
    path.write_text(SOURCE, encoding="utf-8")
    return crosstl.translate(str(path), backend="directx", format_output=False)


def constants(set_bytes):
    data = bytearray(64)
    struct.pack_into("<f", data, 8, 0.25)
    struct.pack_into("<f", data, 56, 0.5)
    for byte in set_bytes:
        data[byte] = 1
    return {
        offset: struct.unpack_from("<f", data, offset)[0] for offset in range(0, 64, 4)
    }


def test_metal_booleans_are_read_from_their_bytes(tmp_path):
    code = translate(tmp_path)
    assert re.search(r"p\.on = \(\(\w+\[0\]\.x & 0xff0000u\) != 0u\);", code), code
    assert re.search(r"p\.many\[4\] = \(\(\w+\[1\]\.x & 0xffu\) != 0u\);", code), code
    if validators.available("hlsl"):
        verdict = validators.validate("hlsl", code, "compute")
        assert verdict.accepted, verdict.log


def test_metal_booleans_have_the_host_values_on_vulkan(tmp_path):
    code = translate(tmp_path)
    for bits in (0b101010101010101010, 0b010101010101010101, 0, (1 << 18) - 1):
        chosen = [byte for index, byte in enumerate(BYTES) if bits >> index & 1]
        assert _run_hlsl_on_vulkan(tmp_path, code, constants(chosen)) == bits + 0.75
