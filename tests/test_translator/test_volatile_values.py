"""``volatile`` parameters by value and locals, which hold what any other variable holds."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

# PyTorch's ``c10::metal::safe_mod`` takes a volatile number. The other forms are a vector, a structure and an array.
SOURCE = """
#include <metal_stdlib>
using namespace metal;
struct Pair { float first; float second; };
template <typename T, typename U> inline T safe_mod(volatile T x, U y) { return y == 0 ? T(0) : x % y; }
inline float bump(volatile float x, const volatile float y) {
  volatile float sum = x + y; volatile float parts[2] = {x, y};
  x = sum + parts[1]; return x;
}
kernel void go(const device float* s [[buffer(0)]], device float* d [[buffer(1)]]) {
  volatile Pair pair = {s[0], s[1]};
  d[0] = float(safe_mod(int(s[0]), 3));
  d[1] = bump(pair.first, 0.5f);
  d[2] = pair.second;
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_values(tmp_path, target):
    buffers = [("f", [5.0, 7.0]), ("f", [0.0] * 3)]
    _read, written = kernel_values(tmp_path, SOURCE, target, buffers, 1)
    assert [*written] == [2.0, 6.0, 7.0]


@pytest.mark.parametrize("target", ["cuda", "hip", "opencl", "mojo", "metal"])
def test_other_targets_drop_the_qualifier(tmp_path, target):
    path = tmp_path / "go.metal"
    path.write_text(SOURCE)
    assert "volatile" not in crosstl.translate(str(path), target, format_output=False)


def test_a_volatile_buffer_keeps_its_qualifier(tmp_path):
    path = tmp_path / "go.metal"
    path.write_text("""
#include <metal_stdlib>
using namespace metal;
kernel void go(volatile device float* d [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  volatile float x = d[i]; d[i] = x + 1;
}
""")
    code = crosstl.translate(str(path), "opengl", format_output=False)
    assert "volatile" in code
    assert "volatile float x" not in code
