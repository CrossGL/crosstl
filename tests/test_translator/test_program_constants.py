"""HLSL's loose program constants and byte-address accesses in SPIR-V and WGSL output.

``float k;`` at module scope is a member of HLSL's ``$Globals`` constant buffer. SPIR-V and WGSL output declared a
private variable instead, so it read zero, and SPIR-V output took a byte address for the index of a word. The values
are those of DXC's own SPIR-V on the same buffers.
"""

import struct

import pytest

import crosstl
from tests.test_translator.test_memory_views import _results

CONSTANTS = """float k; float3 v; float a[2]; uint f; static float hidden = 2;
RWStructuredBuffer<int> buf;
[numthreads(1, 1, 1)] void main() { buf[0] = int(k); buf[1] = int(v.y + a[1]); buf[2] = f; buf[3] = int(hidden); }
"""

BYTES = """RWStructuredBuffer<int> buf; RWByteAddressBuffer c;
[numthreads(1, 1, 1)] void main() {
    c.Store(12, 7); c.Store2(20, uint2(8, 9));
    buf[0] = c.Load(12); buf[1] = c.Load2(20).y; buf[2] = c.Load3(4).x; buf[3] = int(asfloat(c.Load2(8)).x * 2);
}
"""


def _bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _written(tmp_path, source, target):
    path = tmp_path / "kernel.hlsl"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


def test_program_constants_are_read_from_the_constant_buffer(tmp_path):
    block = [0] * 64
    block[0], block[2] = _bits(3.0), _bits(4.0)
    block[8], block[9] = _bits(5.0), 6
    found = _results(tmp_path, "vulkan", CONSTANTS, ".hlsl", [block, [0] * 64])
    assert found[1][:4] == [3, 9, 6, 2]


def test_program_constants_are_a_uniform_block_in_wgsl(tmp_path):
    code = _written(tmp_path, CONSTANTS, "wgsl")
    assert "@group(0) @binding(0)\nvar<uniform>" in code
    assert "var<private> k" not in code
    assert "var<private> hidden" in code


@pytest.mark.parametrize("target", ["hlsl", "metal", "opengl"])
def test_other_targets_keep_their_own_form(tmp_path, target):
    assert "struct Globals" not in _written(tmp_path, CONSTANTS, target)


@pytest.mark.parametrize("target", ["vulkan", "slang"])
def test_a_byte_address_counts_bytes(tmp_path, target):
    words = [0] * 64
    words[1], words[2] = 11, _bits(6.5)
    found = _results(tmp_path, target, BYTES, ".hlsl", [[0] * 64, words])
    assert found[0][:4] == [7, 9, 11, 13]
    assert [found[1][3], found[1][5], found[1][6]] == [7, 8, 9]
