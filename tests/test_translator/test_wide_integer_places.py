"""64-bit integers of HLSL buffers in WGSL and GLSL ES, which have none, read from the bytes that the host writes."""

import struct

import pytest

import crosstl
from crosstl.translator.semantics import wide_integers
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
# ``Inner`` is also the element of a structured buffer, where the elements of ``list`` are 4 bytes apart, not 16.
HELD = """
struct Inner { uint value; uint64_t key; uint list[2]; };
cbuffer Settings : register(b0) { uint first; Inner inner; uint last; Inner more[2]; };
RWStructuredBuffer<uint> result : register(u1);
StructuredBuffer<Inner> items : register(t2);
uint high(Inner item) { return (uint)(item.key >> 32); }
[numthreads(1, 1, 1)] void main() {
  Inner copy = inner;
  result[0] = first; result[1] = inner.value; result[2] = (uint)inner.key; result[3] = high(copy);
  result[4] = inner.list[1]; result[5] = last; result[6] = (uint)more[1].key;
  result[7] = (uint)items[1].key; result[8] = items[1].list[1];
}
"""
ALIASES = """
typedef uint64_t wide;
typedef wide key_type;
typedef struct { uint value; key_type key; } Item;
cbuffer Settings : register(b0) { uint first; key_type key; };
RWStructuredBuffer<uint> result : register(u1);
StructuredBuffer<Item> items : register(t2);
key_type twice(key_type value) { return value * 2; }
[numthreads(1, 1, 1)] void main() {
  Item item = items[1];
  result[0] = (uint)(key >> 32); result[1] = (uint)(item.key >> 32); result[2] = (uint)(twice(item.key) >> 32);
}
"""
RETURNED = """
struct Item { uint value; uint64_t key; };
StructuredBuffer<Item> items : register(t0);
RWStructuredBuffer<uint> result : register(u1);
ByteAddressBuffer raw : register(t2);
Item get(uint i) { return items[i]; }
Item get(float x) { return items[1]; }
[numthreads(1, 1, 1)] void main() {
  result[0] = (uint)(raw.Load<Item>(16).key >> 32); result[1] = (uint)(get(0u).key >> 32);
  result[2] = (uint)(get(1.0).key >> 32); result[3] = get(1u).key > get(0u).key ? 1 : 2;
}
"""
CHOSEN = """
struct Item { uint value; ulong key; };
__global__ void kernel_main(const Item* items, uint* result) {
  Item a = items[0], b = items[1];
  result[0] = (uint)((result[1] > 5 ? a : b).key >> 32);
}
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
    result = _run(tmp_path, CONSTANTS, target, [("B", list(data)), ("I", [0] * 7)])
    assert result[-1] == [1, 5, 3, 2, 41, 3, 4]


def _words(*values):
    return ("I", list(values))


@pytest.mark.parametrize("target", LANGUAGES)
def test_a_structure_in_a_constant_buffer(tmp_path, target):
    def held(value):
        key = (value << 32) + value + 1
        return struct.pack("<I4xQI12xI", value, key, value + 2, value + 3)

    data = struct.pack("<I12x", 1) + held(10) + struct.pack("<I8x", 2)
    data += held(20) + bytes(12) + held(30)
    items = [struct.pack("<I4xQII", v, (v << 32) + v, v + 1, v + 2) for v in (40, 50)]
    buffers = [
        ("B", list(data + bytes(-len(data) % 16))),
        _words(*[0] * 9),
        ("B", list(b"".join(items))),
    ]
    result = _run(tmp_path, HELD, target, buffers)
    assert result[1] == [1, 10, 11, 10, 13, 2, 31, 50, 52]


@pytest.mark.parametrize("target", LANGUAGES)
def test_an_integer_whose_type_has_another_name(tmp_path, target):
    buffers = [_words(1, 0, 5, 6), _words(0, 0, 0), _words(0, 0, 0, 0, 0, 0, 9, 7)]
    assert _run(tmp_path, ALIASES, target, buffers)[1] == [6, 7, 14]


@pytest.mark.parametrize("target", LANGUAGES)
def test_a_member_of_a_returned_structure(tmp_path, target):
    items = _words(0, 0, 1, 2, 0, 0, 3, 4)
    buffers = [items, _words(0, 0, 0, 0), _words(0, 0, 0, 0, 0, 0, 5, 6)]
    assert _run(tmp_path, RETURNED, target, buffers)[1] == [6, 2, 4, 1]


@pytest.mark.parametrize("target", LANGUAGES)
def test_a_member_of_a_chosen_structure(tmp_path, target):
    path = tmp_path / "kernel.cu"
    path.write_text(CHOSEN)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    buffers = [_words(0, 0, 1, 2, 0, 0, 3, 4), _words(0, 9)]
    result = run_code(tmp_path, LANGUAGES[target], code, buffers, 1)
    assert result[1][0] == 2


def test_a_buffer_that_cannot_keep_its_places_is_refused(monkeypatch, tmp_path):
    monkeypatch.setattr(
        wide_integers, "keep_places", lambda program, before: before[0][0]
    )
    path = tmp_path / "kernel.hlsl"
    path.write_text(CONSTANTS)
    with pytest.raises(
        wide_integers.WideIntegerUnsupportedError, match="HLSL aligns to 8 bytes"
    ):
        crosstl.translate(str(path), backend="wgsl")
