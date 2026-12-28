"""Constants of the calling function as template arguments: ``const int n = 3; scaled<n>(x)``."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

SOURCE = """
#include <metal_stdlib>
using namespace metal;
template <int N, typename T> T scaled(T x, int k) { return x * T(N) + T(k); }
template <typename T, int N = 2> T twice(T x) { return x * T(N); }
template <bool B, int M, typename T> T pick(T x) { return B ? x : x + T(M); }
int other(int x) { const int steps = 5; return scaled<steps>(x, 0); }
kernel void k(device int* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    constexpr int steps = 3;
    const int more = steps / 2 + 1;
    constexpr bool on = false;
    int value = int(i) + 1;
    o[6 * i] = scaled<steps>(value, 1);
    o[6 * i + 1] = scaled<steps + more>(value, more);
    o[6 * i + 2] = other(value) + twice(value);
    o[6 * i + 3] = pick<on, more>(value);
    { constexpr int steps = 7; o[6 * i + 4] = scaled<steps>(value, 2); }
    for (int j = 0; j < 1; j++) { const int steps = 9; o[6 * i + 5] = scaled<steps>(value, 2); }
    o[6 * i + 5] += scaled<steps>(value, 4);
}
"""


def _expected(value):
    return [
        value * 3 + 1,
        value * 5 + 2,
        value * 5 + value * 2,
        value + 2,
        value * 7 + 2,
        value * 9 + 2 + value * 3 + 4,
    ]


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan"])
def test_constants_of_the_calling_function_are_template_arguments(tmp_path, target):
    values = kernel_values(tmp_path, SOURCE, target, [("i", [0] * 12)], 2)
    assert values[0] == _expected(1) + _expected(2)


@pytest.mark.parametrize("target", ["metal", "cgl", "wgsl", "slang", "cuda"])
def test_no_call_keeps_the_name_of_a_constant(tmp_path, target):
    path = tmp_path / "k.metal"
    path.write_text(SOURCE)
    code = crosstl.translate(str(path), backend=target)
    for number in (3, 5, 7, 9):
        assert f"scaled_{number}_int" in code
