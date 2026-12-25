"""MSL's packed colour functions, ``signbit`` and squared lengths outside Metal, run on Vulkan."""

import struct

import pytest

from tests.test_translator.test_memory_views import _results

SOURCE = """#include <metal_stdlib>
using namespace metal;
kernel void probe(device float* fin [[buffer(0)]], device uint* outp [[buffer(1)]]) {
    float4 v = float4(fin[0], fin[1], fin[2], fin[3]);
    outp[0] = pack_float_to_unorm10a2(v);
    outp[1] = pack_float_to_snorm10a2(-v);
    outp[2] = pack_float_to_srgb_unorm4x8(v);
    outp[3] = pack_half_to_unorm4x8(half4(v));
    outp[4] = pack_half_to_snorm2x16(half2(-v.xy));
    float4 a = unpack_unorm10a2_to_float(0x9FF003FFu);
    outp[5] = uint(a.x) + 10u * uint(a.y) + 100u * uint(a.z * 1023.0 + 0.5) + 1000000u * uint(a.w * 3.0 + 0.5);
    float4 b = unpack_snorm10a2_to_float(0xDFF00200u);
    outp[6] = uint(b.x + 2.0) + 10u * uint(b.y + 2.0) + 100u * uint(b.z + 2.0) + 1000u * uint(b.w + 2.0);
    float4 c = float4(unpack_unorm4x8_srgb_to_half(0x80FF8000u));
    outp[7] = uint(c.x) + 10u * uint(c.y * 1000.0 + 0.5) + 100000u * uint(c.z) + 1000000u * uint(c.w * 255.0 + 0.5);
    bool3 s = signbit(float3(-v.x, fin[4], v.y));
    outp[8] = uint(s.x) + 10u * uint(s.y) + 100u * uint(s.z);
    outp[9] = uint(length_squared(float3(1.0, 2.0, 3.0)) + distance_squared(v.wz, v.xy) * 16.0);
}
"""


@pytest.mark.parametrize("target", ["wgsl", "vulkan", "slang"])
def test_values_match_the_formats(tmp_path, target):
    given = [0.25, 0.5, 0.75, 1.0, -0.0]
    words = list(struct.unpack("<5I", struct.pack("<5f", *given)))
    _given, outp = _results(tmp_path, target, SOURCE, ".metal", [words, [0] * 10])
    assert outp[0] == 256 | 512 << 10 | 767 << 20 | 3 << 30
    assert (
        outp[1] == (-128 & 1023) | (-255 & 1023) << 10 | (-383 & 1023) << 20 | 3 << 30
    )
    # 0.25, 0.5 and 0.75 are 137, 188 and 225 in sRGB.
    assert outp[2] == 137 | 188 << 8 | 225 << 16 | 255 << 24
    assert outp[3] == 64 | 128 << 8 | 191 << 16 | 255 << 24
    # -0.5 is halfway between two values, and the target's own function picks one.
    assert outp[4] & 0xFFFF == -8192 & 0xFFFF
    assert outp[4] >> 16 in (-16383 & 0xFFFF, -16384 & 0xFFFF)
    assert outp[5] == 1 + 100 * 511 + 2000000
    assert outp[6] == 1 + 10 * 2 + 100 * 3 + 1000 * 1
    assert outp[7] == 10 * 216 + 100000 + 128 * 1000000
    assert outp[8] == 11
    assert outp[9] == 14 + 10
