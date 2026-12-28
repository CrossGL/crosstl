"""Helpers that take a buffer as ``void*`` and read or write another type at a byte offset, as PyTorch's kernels do."""

import struct

import pytest

from .test_memory_views import _results

TARGETS = ("directx", "opengl", "vulkan", "slang", "wgsl")

HELPERS = """#include <metal_stdlib>
using namespace metal;
template <typename T>
device T& ref_at(device void* p, long offset) {
  return *(device T*)((device char*)p + offset);
}
template <typename T>
T val_at(device const void* p, long offset) {
  return *(device const T*)((device const char*)p + offset);
}
"""


def _words(layout, *values):
    data = struct.pack(f"<{layout}", *values)
    return list(struct.unpack(f"<{len(data) // 4}I", data))


def _bfloat(value):
    return struct.unpack("<I", struct.pack("<f", value))[0] >> 16


@pytest.mark.parametrize("target", TARGETS)
def test_values_of_another_type_at_a_byte_offset(tmp_path, target):
    source = HELPERS + """
kernel void add(device void* result [[buffer(0)]], device const char* data [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {
  float a = val_at<float>(data, 4);
  float2 b = val_at<float2>(data, 8);
  short c = val_at<short>(data, 2);
  ref_at<float>(result, 0) = a + b.y;
  ref_at<int>(result, 4) = c;
  ref_at<float2>(result, 8) += b;
}
"""
    data = _words("hhfff", 7, -3, 1.5, 2.0, 0.25)
    result, _ = _results(
        tmp_path, target, source, ".metal", [_words("ffff", 0, 0, 10, 20), data]
    )
    assert result == _words("fiff", 1.75, -3, 12.0, 20.25)


@pytest.mark.parametrize("target", ("directx", "opengl", "vulkan"))
def test_bfloat_values_at_a_byte_offset(tmp_path, target):
    source = HELPERS + """
kernel void add(device void* result [[buffer(0)]], device const char* data [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {
  ref_at<bfloat>(result, 2) = val_at<bfloat>(data, 0) + val_at<bfloat>(data, 2);
  ref_at<bfloat2>(result, 4) = val_at<bfloat2>(data, 4);
}
"""
    data = _words("4H", *map(_bfloat, (1.5, -4.0, 3.0, 0.5)))
    result, _ = _results(
        tmp_path, target, source, ".metal", [_words("HHI", 9, 9, 0), data]
    )
    assert result == _words("4H", 9, *map(_bfloat, (-2.5, 3.0, 0.5)))


@pytest.mark.parametrize("target", TARGETS)
def test_one_helper_reads_buffers_of_two_types(tmp_path, target):
    source = HELPERS + """
kernel void add(device uint* result [[buffer(0)]], device const float* a [[buffer(1)]],
                device const int* b [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  result[0] = val_at<uint>(a, 4) + val_at<uint>(b, 0);
}
"""
    buffers = [[0], [0, 100], [23]]
    assert _results(tmp_path, target, source, ".metal", buffers)[0] == [123]


@pytest.mark.parametrize("target", ("directx", "vulkan"))
def test_one_lane_of_a_bfloat_vector_that_a_cast_pointer_reads(tmp_path, target):
    source = HELPERS + """
kernel void read(const device bfloat* base [[buffer(0)]], device float* result [[buffer(1)]],
                 constant uint* at [[buffer(2)]]) {
  const device vec<bfloat, 4>* values = (const device vec<bfloat, 4>*)(base + at[0]);
  result[0] = float((*values)[at[1] & 3u]);
}
"""
    data = _words("8H", *map(_bfloat, (1.0, 2.0, 3.0, 4.0, 5.0, -6.0, 7.0, 8.0)))
    _, result, _ = _results(tmp_path, target, source, ".metal", [data, [0], [4, 5]])
    assert result == _words("f", -6.0)


@pytest.mark.parametrize("target", ("directx", "opengl", "vulkan"))
def test_a_bfloat_element_indexed_by_a_buffer_accumulates(tmp_path, target):
    source = """#include <metal_stdlib>
using namespace metal;
kernel void add(device bfloat* result [[buffer(0)]], constant uint* index [[buffer(1)]]) {
  result[index[0] + index[1]] += 1;
}
"""
    if target == "opengl":
        first, expected = _words("ff", 2.0, 3.0), _words("ff", 2.0, 4.0)
    else:
        first = _words("2H", *map(_bfloat, (2.0, 3.0)))
        expected = _words("2H", *map(_bfloat, (2.0, 4.0)))
    result, _ = _results(tmp_path, target, source, ".metal", [first, [0, 1]])
    assert result == expected
