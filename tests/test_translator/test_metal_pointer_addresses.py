"""The low bits of pointer addresses, which copy loops and packed atomics read, and buffers with large elements."""

import re
import struct

import pytest

import crosstl
from crosstl.translator.semantics.large_buffer_elements import ELEMENT_LIMIT

from .test_memory_views import _results

TARGETS = ("directx", "opengl", "vulkan", "slang", "wgsl")
HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"

COPY = HEADER + """
inline uint copy_run(device uchar* dst, device const uchar* src, uint n) {
  const uint align = (reinterpret_cast<ulong>(dst) | reinterpret_cast<ulong>(src)) & 15;
  uint i = 0;
  if (align == 0) {
    for (; i + 16 <= n; i += 16) {
      *reinterpret_cast<device uint4*>(dst + i) = *reinterpret_cast<device const uint4*>(src + i);
    }
  } else if ((align & 3) == 0) {
    for (; i + 4 <= n; i += 4) {
      *reinterpret_cast<device uint*>(dst + i) = *reinterpret_cast<device const uint*>(src + i);
    }
  } else if ((align & 1) == 0) {
    for (; i + 2 <= n; i += 2) {
      *reinterpret_cast<device ushort*>(dst + i) = *reinterpret_cast<device const ushort*>(src + i);
    }
  }
  for (; i < n; ++i) { dst[i] = src[i]; }
  return align;
}
kernel void run(device uchar* dest [[buffer(0)]], device const uchar* from [[buffer(1)]],
                constant uint4& p [[buffer(2)]], device uint* found [[buffer(3)]]) {
  found[0] = copy_run(dest + p.x, from + p.y, p.z);
}
"""


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "to, start, count, align",
    [(16, 0, 18, 0), (4, 8, 9, 12), (6, 2, 7, 6), (3, 1, 5, 3)],
)
def test_a_copy_picks_its_width_from_the_alignment(
    tmp_path, target, to, start, count, align
):
    data = bytes(range(1, 33))
    words = list(struct.unpack("<8I", data))
    buffers = [[0] * 12, words, [to, start, count, 0], [99]]
    result, _, _, found = _results(tmp_path, target, COPY, ".metal", buffers)
    expected = bytearray(48)
    expected[to : to + count] = data[start : start + count]
    assert struct.pack("<12I", *result) == bytes(expected)
    assert found == [align]


@pytest.mark.parametrize("target", ("directx", "opengl", "vulkan", "slang"))
def test_a_variable_holds_an_address(tmp_path, target):
    source = HEADER + """
inline uint lane(device char* data) {
  auto addr = reinterpret_cast<ulong>(data);
  auto misalign = (addr % 4) / 2;
  return uint(misalign);
}
kernel void run(device uint* o [[buffer(0)]], device char* data [[buffer(1)]], constant uint* at [[buffer(2)]]) {
  o[0] = lane(data + at[0]);
  o[1] = lane(data + at[1]);
  data[at[0]] = 7;
}
"""
    result, data, _ = _results(
        tmp_path, target, source, ".metal", [[9, 9], [0] * 8, [6, 4]]
    )
    assert result == [1, 0]
    # A buffer that no pointer to another type reads holds each 8-bit element in 32 bits, except in Slang.
    expected = [0] * 8
    index, value = (1, 7 << 16) if target == "slang" else (6, 7)
    expected[index] = value
    assert data == expected


HALVES = HEADER + """
template <typename T> static void add_to(device atomic<uint>* data, long offset, T value) {
  auto addr = reinterpret_cast<ulong>(data);
  auto misalign = (addr % alignof(atomic<uint>)) / sizeof(T);
  data = reinterpret_cast<device atomic<uint>*>(reinterpret_cast<device char*>(data) - misalign * sizeof(T));
  offset += misalign;
  auto ptr = data + (offset / 2);
  auto old = atomic_load_explicit(ptr, memory_order_relaxed);
  union { uint i; T t[2]; } val;
  do {
    val.i = old;
    UPDATE;
  } while (!atomic_compare_exchange_weak_explicit(ptr, &old, val.i, memory_order_relaxed, memory_order_relaxed));
}
kernel void run(device DATA* data [[buffer(0)]]) { CALLS }
"""


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "update",
    ["val.t[offset & 1] += value", "val.t[offset & 1] = val.t[offset & 1] + value"],
    ids=["compound", "written-out"],
)
@pytest.mark.parametrize(
    "data, calls",
    [
        ("atomic<uint>", "add_to<ushort>(data, 3, 5); add_to<ushort>(data, 0, 7);"),
        (
            "ushort",
            "add_to<ushort>(reinterpret_cast<device atomic<uint>*>(data + 1), 2, 5);"
            " add_to<ushort>(reinterpret_cast<device atomic<uint>*>(data), 0, 7);",
        ),
    ],
    ids=["aligned", "misaligned"],
)
def test_an_atomic_on_half_a_word(tmp_path, target, update, data, calls):
    """PyTorch's ``atomic_add_helper``: neither form of the update may leave the conversion of a buffer to a number."""
    source = HALVES.replace("UPDATE", update).replace("DATA", data)
    (result,) = _results(
        tmp_path,
        target,
        source.replace("CALLS", calls),
        ".metal",
        [[0x00020001, 0x00040003]],
    )
    assert result == [0x00020008, 0x00090003]


HELD = HEADER + """
struct Row { device const int* sizes; int more; };
int read(device const int* sizes, int i) { return sizes[i]; }
int through(thread Row& row, int i) { return read(row.sizes, i) + row.more; }
void add_half(device atomic<uint>* data, uint at, ushort value) {
  auto address = reinterpret_cast<ulong>(data);
  auto skew = (address % alignof(atomic<uint>)) / sizeof(ushort);
  data = reinterpret_cast<device atomic<uint>*>(reinterpret_cast<device char*>(data) - skew * sizeof(ushort));
  at += skew;
  atomic_fetch_add_explicit(data + at / 2, uint(value) << (at % 2 * 16), memory_order_relaxed);
}
kernel void run(device ushort* data [[buffer(0)]], device const int* sizes [[buffer(1)]]) {
  Row row{sizes + 1, 2};
  add_half(reinterpret_cast<device atomic<uint>*>(data + 1), 0, through(row, 0));
  add_half(reinterpret_cast<device atomic<uint>*>(data), 0, through(row, 1));
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_an_address_beside_pointers_that_a_structure_holds(tmp_path, target):
    """PyTorch's pooling kernels: HLSL and GLSL output write the address once the pointers are apart from the structure."""
    data, sizes = [0x00020001, 0x00040003], [50, 60, 70]
    result, _ = _results(tmp_path, target, HELD, ".metal", [data, sizes])
    assert result == [0x00020001 + (62 << 16) + 72, 0x00040003]


@pytest.mark.parametrize("target", TARGETS)
def test_a_whole_address_is_refused(tmp_path, target):
    path = tmp_path / "whole.metal"
    path.write_text(HEADER + """
kernel void run(device uint* o [[buffer(0)]], device char* data [[buffer(1)]], constant uint& n [[buffer(2)]]) {
  o[0] = uint(reinterpret_cast<ulong>(data + n) >> 4);
}
""")
    with pytest.raises(ValueError):
        crosstl.translate(str(path), target)


LOG = HEADER + """
struct Message { char text[128]; uint line; };
struct Log { atomic<uint> count; Message message[30]; };
kernel void run(device Log* log [[buffer(0)]], device const int* v [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  if (v[i] < 0) {
    uint at = atomic_fetch_add_explicit(&log->count, 1, memory_order_relaxed);
    if (at < 30) {
      device auto* m = &log->message[at];
      m->text[0] = 'a';
      m->text[1] = 'b';
      m->line = 40 + i;
    }
  }
}
"""


def test_a_buffer_of_large_elements_is_written_as_words(tmp_path):
    path = tmp_path / "log.metal"
    path.write_text(LOG)
    code = crosstl.translate(str(path), "directx")
    assert re.search(r"RWStructuredBuffer<uint>\s+log\b", code)
    small = LOG.replace("text[128]", "text[4]")
    path.write_text(small.replace("char text", "int text"))
    assert ELEMENT_LIMIT > 4 + 30 * 20
    assert "RWStructuredBuffer<Log>" in crosstl.translate(str(path), "directx")


def test_a_buffer_of_large_elements_keeps_the_bytes_of_the_source(tmp_path):
    words = [1] + [0] * 990
    result, _ = _results(tmp_path, "directx", LOG, ".metal", [words, [0xFFFFFFFF]])
    expected = [2] + [0] * 990
    second = 1 + 33
    expected[second] = ord("a") | ord("b") << 8
    expected[second + 32] = 40
    assert result == expected
