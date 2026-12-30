"""Kernel templates that call helper templates whose arguments have types of their own."""

import re

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

# ``offset_at`` works on integers in every kernel. No kernel has an ``offset_at<tiny>``, whose product no program
# operator and no built-in one of the importer takes.
SOURCE = """#include <metal_stdlib>
using namespace metal;
struct tiny {
  uchar bits;
  tiny() = default;
  tiny(float value) : bits(uchar(value * 16.0f)) {}
  operator float() const { return float(bits) / 16.0f; }
};
struct equal_to {
  template <typename T> bool operator()(const T a, const T b) { return a == b; }
};
template <typename T>
T offset_at(thread T position[2], constant long* strides) {
  T offset = 0;
  for (uint i = 0; i < 2; ++i) offset += position[i] * T(strides[i]);
  return offset;
}
template <typename T, typename F>
[[kernel]] void compare(device const T* a [[buffer(0)]], device const T* b [[buffer(1)]],
                        device int* out [[buffer(2)]], constant long* strides [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
  F f;
  int position[2] = {int(i), int(i) / 2};
  const auto place = offset_at(position, strides);
  out[i] = f(a[place], b[place]);
}
#define KERNEL(T) \\
  template [[host_name("equal_" #T)]] [[kernel]] void compare<T, equal_to>( \\
      device const T*, device const T*, device int*, constant long*, uint);
"""


def _translated(tmp_path, target, types):
    import crosstl

    path = tmp_path / "compare.metal"
    path.write_text(SOURCE + "".join(f"KERNEL({name})\n" for name in types))
    return crosstl.translate(str(path), target, format_output=False)


@pytest.mark.parametrize("target", ["directx", "vulkan", "wgsl"])
def test_helpers_are_instantiated_for_the_types_of_their_calls(tmp_path, target):
    output = _translated(tmp_path, target, ["tiny", "half", "int"])
    assert not re.search(r"offset_at_(tiny|half)", output)


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_values(tmp_path, target):
    buffers = [
        ("i", [5, 6, 7, 8, 9, 10]),
        ("i", [5, 0, 7, 8, 1, 10]),
        ("i", [9] * 4),
        ("q", [1, 2]),
    ]
    written = kernel_values(tmp_path, SOURCE + "KERNEL(int)\n", target, buffers, 4)
    assert [*written[2]] == [1, 0, 0, 1]
