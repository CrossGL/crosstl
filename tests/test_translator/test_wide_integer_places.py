"""64-bit integers of HLSL buffers in WGSL and GLSL ES, which have none, read from the bytes that the host writes."""

import struct

import pytest

import crosstl
from crosstl.translator.semantics.wide_integers import WideIntegerUnsupportedError
from tests.kernel_value_helpers import run_code

LANGUAGES = {"opengl": "glsl", "gles": "glsl", "wgsl": "wgsl"}
ELEMENTS = {
    "after a word": ("uint value; uint64_t key;", "<I4xQ"),
    "before a word": ("uint64_t key; uint value;", "<QI4x"),
    "between words": ("uint value; int64_t key; uint3 more; uint last;", None),
}
STRUCTURED = """
struct Item { %s };
StructuredBuffer<Item> items : register(t0);
RWStructuredBuffer<uint> result : register(u1);
[numthreads(4, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
  Item item = items[id.x];
  result[3 * id.x] = item.value;
  result[3 * id.x + 1] = (uint)item.key;
  result[3 * id.x + 2] = (uint)(item.key >> 32);
}
"""
CONSTANTS = """
cbuffer Settings : register(b0) {
  uint first; uint64_t wide; uint second; uint64_t list[2]; uint third; int64_t last;
};
RWStructuredBuffer<uint> result : register(u1);
[numthreads(1, 1, 1)] void main() {
  result[0] = first; result[1] = (uint)wide; result[2] = (uint)(wide >> 32); result[3] = second;
  result[4] = (uint)list[1]; result[5] = third; result[6] = (uint)(last >> 32);
}
"""
HELD = """
struct Inner { uint value; uint64_t key; };
cbuffer Settings : register(b0) { Inner inner; };
RWStructuredBuffer<uint> result : register(u1);
[numthreads(1, 1, 1)] void main() { result[0] = (uint)inner.key; }
"""


def _run(tmp_path, source, target, buffers):
    path = tmp_path / "kernel.hlsl"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    return run_code(tmp_path, LANGUAGES[target], code, buffers, 1)


@pytest.mark.parametrize("target", LANGUAGES)
@pytest.mark.parametrize("name", ELEMENTS)
def test_an_element_of_a_structured_buffer(tmp_path, target, name):
    members, form = ELEMENTS[name]
    data, expected = b"", []
    for i in range(4):
        value, key = 10 + i, ((i + 1) << 32) + 100 + i
        expected += [value, key & 0xFFFFFFFF, key >> 32]
        if form is None:
            data += struct.pack("<I4xq3II", value, key, 7, 8, 9, 6)
        else:
            order = (value, key) if members.startswith("uint value") else (key, value)
            data += struct.pack(form, *order)
    buffers = [("B", list(data)), ("I", [0] * 12)]
    result = _run(tmp_path, STRUCTURED % members, target, buffers)
    assert result[-1] == expected


@pytest.mark.parametrize("target", LANGUAGES)
def test_a_member_of_a_constant_buffer(tmp_path, target):
    wide = [(3 << 32) + 5, (4 << 32) + 6]
    # Elements of an array start a 16-byte register each, and an integer of 8 bytes is aligned to 8.
    data = struct.pack("<I4xQI12xQ8xQI4xq", 1, wide[0], 2, 40, 41, 3, wide[1])
    data += bytes(-len(data) % 16)
    result = _run(
        tmp_path, CONSTANTS, target, [("B", list(data)), ("I", [0] * 7)]
    )
    assert result[-1] == [1, 5, 3, 2, 41, 3, 4]


@pytest.mark.parametrize("target", ("gles", "wgsl"))
def test_a_structure_in_a_constant_buffer_is_refused(tmp_path, target):
    path = tmp_path / "kernel.hlsl"
    path.write_text(HELD)
    with pytest.raises(WideIntegerUnsupportedError, match="'Settings'"):
        crosstl.translate(str(path), backend=target)
