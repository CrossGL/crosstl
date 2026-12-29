"""Members of a union are updated in place, ``word.halves[i] += x``, in the words that hold the union."""

import struct

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

HEADER = """
#include <metal_stdlib>
using namespace metal;
union Word { uint bits; half halves[2]; uchar bytes[4]; float number; short shorts[2]; int whole; };
"""
TARGETS = ["directx", "opengl", "vulkan", "wgsl", "slang"]


def _word(form, *values):
    return struct.unpack("<I", struct.pack(f"<{form}", *values))[0]


@pytest.mark.parametrize("target", TARGETS)
def test_an_update_changes_the_bytes_of_its_member(tmp_path, target):
    source = HEADER + """
kernel void k(device const uint* a [[buffer(0)]], device uint* o [[buffer(1)]],
              uint i [[threadgroup_position_in_grid]]) {
  Word w;
  w.bits = a[0];
  w.halves[i + 1] += 1.5h;
  o[0] = w.bits;
  w.bits = a[1];
  w.bytes[(i + 1) & 3] -= 9;
  uint j = 2;
  w.bytes[j++] <<= 1;
  o[1] = w.bits * 1 + (j - 3);
  w.bits = a[2];
  w.number *= 2;
  w.number++;
  o[2] = w.bits;
  w.bits = a[3];
  w.shorts[1] /= -3;
  w.shorts[0]--;
  o[3] = w.bits;
  w.bits = a[4];
  w.whole %= 5;
  o[4] = w.bits;
}
"""
    words = [
        _word("2e", 0.5, 2.0),
        _word("4B", 1, 7, 200, 4),
        _word("f", 3.25),
        _word("2h", 0, 100),
        _word("i", -13),
    ]
    out = kernel_values(tmp_path, source, target, [("I", words), ("I", [0] * 5)], 1)[1]
    assert out == [
        _word("2e", 0.5, 3.5),
        _word("4B", 1, 254, 144, 4),
        _word("f", 7.5),
        _word("2h", -1, -33),
        _word("i", -3),
    ]


@pytest.mark.parametrize("target", ["directx", "opengl"])
def test_an_update_keeps_the_union(tmp_path, target):
    """A target that refuses the update writes the program once more, with an array of words for the union."""
    path = tmp_path / "kernel.metal"
    path.write_text(HEADER + """
kernel void k(device uint* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  Word w;
  w.bits = o[i];
  w.halves[i & 1] += 1.5h;
  o[i] = w.bits;
}
""")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "struct Word" in code, code


@pytest.mark.parametrize("target", TARGETS)
def test_an_update_of_a_bfloat(tmp_path, target):
    source = HEADER + """
union Pair { uint bits; bfloat parts[2]; };
kernel void k(device const uint* a [[buffer(0)]], device uint* o [[buffer(1)]],
              uint i [[threadgroup_position_in_grid]]) {
  Pair w;
  w.bits = a[0];
  w.parts[i + 1] += bfloat(1.5);
  o[0] = w.bits;
}
"""
    # A bfloat is the upper half of a float: 2 is 0x4000, and 3.5 is 0x4060.
    buffers = [("I", [0x40003F00]), ("I", [0])]
    out = kernel_values(tmp_path, source, target, buffers, 1)[1]
    assert out == [0x40603F00]
