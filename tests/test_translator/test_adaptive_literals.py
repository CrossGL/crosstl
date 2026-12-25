"""Integer literals above the range of ``int`` beside a ``uint``, which wrap at 32 bits in HLSL and Mojo."""

from __future__ import annotations

import pytest

import crosstl

HLSL = """RWStructuredBuffer<uint> o : register(u0);
[numthreads(1, 1, 1)] void main() {
    uint n = o[0];
    o[1] = (n * 2654435761) >> 28;
    o[2] = uint((n * WIDE) >> 28);
}
"""
MOJO = """from gpu.id import global_idx
from memory import UnsafePointer
fn probe(iin: UnsafePointer[Int32], outp: UnsafePointer[Float32]):
    var i = int(global_idx.x)
    var n = UInt32(iin[i])
    var c = n * 2654435761
    outp[i] = Float32(c >> 28)
"""


def _translate(tmp_path, source, suffix, target):
    path = tmp_path / f"in{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), target, format_output=False)


@pytest.mark.parametrize("target", ["directx", "metal", "opengl", "slang", "wgsl"])
@pytest.mark.parametrize("source, suffix", [(HLSL, ".hlsl"), (MOJO, ".mojo")])
def test_large_literals_take_the_unsigned_type_beside_them(
    tmp_path, source, suffix, target
):
    code = _translate(tmp_path, source.replace("WIDE", "7u"), suffix, target)
    assert "n * 2654435761u" in code
    assert "int64" not in code


@pytest.mark.parametrize("source, suffix", [(HLSL, ".hlsl"), (MOJO, ".mojo")])
def test_spirv_multiplies_32_bit_values(tmp_path, source, suffix):
    code = _translate(tmp_path, source.replace("WIDE", "7u"), suffix, "vulkan")
    assert "OpCapability Int64" not in code


def test_a_literal_with_a_64_bit_suffix_keeps_its_type(tmp_path):
    code = _translate(tmp_path, HLSL.replace("WIDE", "2654435761ll"), ".hlsl", "slang")
    assert "n * 2654435761u" in code
    assert "int64_t(2654435761ll)" in code


def test_a_crossgl_literal_that_needs_64_bits_is_one(tmp_path):
    source = """shader M { compute { buffer uint* o; void main() {
        uint n = o[0]; let c = n * 2654435761; o[1] = uint(c >> 28);
    } } }"""
    assert "int64_t c = " in _translate(tmp_path, source, ".cgl", "slang")
