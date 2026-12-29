"""Helpers with reinterpreted pointers that no kernel calls do not change how the kernels are translated."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

KERNEL = """
#include <metal_stdlib>
using namespace metal;
template <typename T>
inline float half_of(device const T* values, uint i) { return float(values[i]) / 2; }
kernel void k(device const half* a [[buffer(0)]], device float* o [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
  o[i] = half_of(a, i);
}
"""
UNREACHED = """
inline void copy_bytes(device uchar* dst, device const uchar* src, uint n) {
  for (uint i = 0; i + 16 <= n; i += 16) {
    *reinterpret_cast<device uint4*>(dst + i) = *reinterpret_cast<device const uint4*>(src + i);
  }
}
inline void copy_twice(device uchar* dst, device const uchar* src, uint n) {
  copy_bytes(dst, src, n);
  copy_bytes(dst + n, src, n);
}
"""
TARGETS = ["directx", "opengl", "vulkan", "wgsl", "slang"]


def translated(tmp_path, source, target):
    path = tmp_path / "kernel.metal"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", TARGETS)
def test_an_unreached_helper_leaves_the_output_alone(tmp_path, target):
    head, kernel = KERNEL.split("template", 1)
    source = head + UNREACHED + "template" + kernel
    assert translated(tmp_path, source, target) == translated(tmp_path, KERNEL, target)


@pytest.mark.parametrize("target", TARGETS)
def test_a_helper_that_a_kernel_calls_stays(tmp_path, target):
    source = "#include <metal_stdlib>\nusing namespace metal;\n" + UNREACHED + """
kernel void k(device uchar* a [[buffer(0)]], device uchar* b [[buffer(1)]]) { copy_twice(b, a, 16); }
"""
    buffers = [("B", list(range(16))), ("B", [0] * 32)]
    options = (
        {} if target in ("vulkan", "slang") else {"narrow_buffer_layout": "source"}
    )
    values = kernel_values(tmp_path, source, target, buffers, 1, **options)
    assert values[1] == [*range(16), *range(16)]


def test_a_library_without_kernels_keeps_its_helpers(tmp_path):
    source = "#include <metal_stdlib>\nusing namespace metal;\n" + """
inline uint word(device const uchar* bytes, uint i) { return *reinterpret_cast<device const uint*>(bytes + i); }
"""
    assert "word" in translated(tmp_path, source, "cgl")
