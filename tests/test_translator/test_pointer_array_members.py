"""Structures that hold an array of pointers, such as the loader of a convolution that keeps one pointer for each row."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

LOADER = """
#include <metal_stdlib>
using namespace metal;
struct Loader {
  const device float* src[2];
  threadgroup float* dst;
  const constant int* sizes;
  short row;
  Loader(const device float* src_, threadgroup float* dst_, const constant int* sizes_, int first)
      : dst(dst_ + first), sizes(sizes_), row(0) {
    for (short i = 0; i < 2; ++i) {
      src[i] = src_ + i * sizes[0] + first;
    }
  }
  void load() const thread {
    for (short i = 0; i < 2; ++i) {
      for (short j = 0; j < 4; ++j) dst[i * 4 + j] = src[i][row * 4 + j];
    }
  }
  void next() thread { ++row; }
};
"""
KERNEL = """
kernel void NAME(const device float* a [[buffer(0)]], device float* out [[buffer(1)]],
                 const constant int* sizes [[buffer(2)]], uint i [[thread_index_in_threadgroup]]) {
  threadgroup float held[8];
  a += 1;
  Loader loader(a, held, sizes, 0);
  loader.next();
  if (i == 0) loader.load();
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (i == 0) for (int k = 0; k < 8; ++k) out[k] = held[k] OP 2.0f;
}
"""
STEP = "{ for (short i = 0; i < 2; ++i) { if (sizes[0] > 2) src[i] += sizes[0] / 2; } }"


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_structure_keeps_a_pointer_for_each_row(tmp_path, target):
    a = [float(k) for k in range(20)]
    source = LOADER + KERNEL.replace("NAME", "scaled").replace("OP", "*")
    buffers = [("f", a), ("f", [0.0] * 8), ("i", [6])]
    out = kernel_values(tmp_path, source, target, buffers, 1)[1]
    assert out == [2 * a[1 + 4 + row * 6 + k] for row in (0, 1) for k in range(4)]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_the_pointers_move_together(tmp_path, target):
    a = [float(k) for k in range(20)]
    source = LOADER.replace("{ ++row; }", STEP) + KERNEL.replace(
        "NAME", "scaled"
    ).replace("OP", "*")
    buffers = [("f", a), ("f", [0.0] * 8), ("i", [6])]
    out = kernel_values(tmp_path, source, target, buffers, 1)[1]
    assert out == [2 * a[1 + 3 + row * 6 + k] for row in (0, 1) for k in range(4)]


@pytest.mark.parametrize("target", ["directx", "vulkan", "wgsl", "slang", "rust"])
def test_two_kernels_share_the_structure(tmp_path, target):
    path = tmp_path / "kernels.metal"
    path.write_text(
        LOADER.replace("{ ++row; }", STEP)
        + KERNEL.replace("NAME", "scaled").replace("OP", "*")
        + KERNEL.replace("NAME", "shifted").replace("OP", "+")
    )
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "shifted" in code
