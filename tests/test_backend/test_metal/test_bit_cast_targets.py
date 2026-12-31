"""Bit casts to and from typedefs, and to types of two words such as ``unsigned int``."""

import struct

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

SOURCE = """
#include <metal_stdlib>
using namespace metal;
typedef uint Word;
using Words = uint2;
typedef ushort2 Halves;
typedef unsigned char Byte;
kernel void k(device const float* f [[buffer(0)]], device uint* o [[buffer(1)]], device const int* i [[buffer(2)]]) {
    short small = short(i[0]);
    typedef short2 Signed;
    typedef short Named;
    Named named = Named(i[0]);
    o[0] = as_type<unsigned int>(f[0]);
    o[1] = as_type<unsigned>(f[1]);
    o[2] = as_type<unsigned short>(small);
    o[3] = as_type<vec<unsigned int, 2>>(float2(f[0], f[1])).y;
    o[4] = as_type<Word>(f[0]);
    o[5] = as_type<Words>(float2(f[0], f[1])).x;
    o[6] = as_type<Halves>(f[0]).y;
    o[7] = as_type<uint>(as_type<Signed>(f[1]));
    o[8] = as_type<Byte>(char(small));
    o[9] = as_type<unsigned int>(f[0]) + 1;
    o[10] = as_type<ushort>(named);
}
"""


def _bits(value):
    return struct.unpack("I", struct.pack("f", value))[0]


@pytest.mark.parametrize(
    "target", ["vulkan", "directx", "opengl", "wgsl", "slang", "metal"]
)
def test_a_bit_cast_names_its_type_in_any_way(tmp_path, target):
    one, two = _bits(1.5), _bits(-3.25)
    source, options = SOURCE, {}
    if target == "metal":
        path = tmp_path / "casts.metal"
        path.write_text(SOURCE)
        source = crosstl.translate(str(path), "metal", format_output=False)
        assert "unsigned" not in source
        target = "vulkan"
        options = {"source_options": {"threadgroup_size": [1, 1, 1]}}
    buffers = [("f", [1.5, -3.25]), ("I", [0] * 11), ("i", [-2, 0])]
    results = kernel_values(tmp_path, source, target, buffers, 1, **options)
    expected = [one, two, 65534, two, one, one, one >> 16, two, 254, one + 1, 65534]
    assert results[1] == expected


@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl", "wgsl", "slang"])
def test_crossgl_casts_the_bits_of_named_types(tmp_path, target):
    source = """shader S {
    typedef int16 Small;
    typedef uint16 Bits;
    RWStructuredBuffer<int> o @binding(0);
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {
            Small c = int16(o[0]);
            o[1] = int(as_type<uint16>(c));
            o[2] = int(as_type<Bits>(int16(o[0])));
        }
    }
}
"""
    results = kernel_values(
        tmp_path, source, target, [("i", [-2, 0, 0])], 1, suffix=".cgl"
    )
    assert results == [[-2, 65534, 65534]]
