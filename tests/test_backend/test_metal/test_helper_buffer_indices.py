"""``[[buffer(n)]]`` on a parameter of a helper, which Metal ignores, as MLX's matrix-vector kernels have it."""

import pytest

import crosstl

from ...test_translator.test_memory_views import _results

SOURCE = """#include <metal_stdlib>
using namespace metal;
struct Kernel {
  static void run(const device int* m [[buffer(0)]], device int* o [[buffer(1)]], int row) {
    m += row * 2;
    const device int2* pairs = (const device int2*)m;
    o[row] = pairs[0].x * 10 + pairs[1].y;
  }
};
void last(const device int* m [[buffer(4)]], device int* o [[buffer(5)]], int at) { o[at] = m[at]; }
kernel void multiply(const device int* m [[buffer(0)]], device int* o [[buffer(1)]]) {
  m += 1;
  Kernel::run(m, o, 0);
  Kernel::run(m, o, 1);
  last(m, o, 2);
}
"""

SHARED = """#include <metal_stdlib>
using namespace metal;
constant int groups = COUNT;
void run(const device float* m [[buffer(0)]], device float* o [[buffer(1)]],
         threadgroup float* sums [[threadgroup(0)]], uint t) {
  m += 2 * t;
  if (groups > 1) {
    threadgroup float* mine = sums + t;
    mine[0] = m[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o[t] = mine[0];
  } else {
    o[t] = m[0];
  }
}
kernel void add(const device float* m [[buffer(0)]], device float* o [[buffer(1)]],
                threadgroup float* sums [[threadgroup(0)]], uint t [[thread_index_in_threadgroup]]) {
  m += 1;
  run(m, o, groups > 1 ? sums : nullptr, t);
}
"""


@pytest.mark.parametrize("target", ("directx", "opengl", "vulkan", "wgsl"))
def test_a_helper_with_buffer_indices_takes_a_moved_pointer(tmp_path, target):
    result = _results(tmp_path, target, SOURCE, ".metal", [list(range(8)), [0] * 3])
    assert result[1] == [14, 36, 3]


def test_the_import_declares_the_parameters_as_pointers(tmp_path):
    path = tmp_path / "indices.metal"
    path.write_text(SOURCE, encoding="utf-8")
    code = crosstl.translate(str(path), "cgl", format_output=False)
    assert "last(const device int* m, device int* o" in code
    assert "multiply(StructuredBuffer<int> m @buffer(0)" in code


@pytest.mark.parametrize("groups", (1, 8))
def test_such_a_helper_shares_the_workgroup_memory_of_its_caller(tmp_path, groups):
    path = tmp_path / "shared.metal"
    path.write_text(SHARED.replace("COUNT", str(groups)), encoding="utf-8")
    code = crosstl.translate(str(path), "opengl", format_output=False)
    assert ("mine" in code) == (groups > 1)
