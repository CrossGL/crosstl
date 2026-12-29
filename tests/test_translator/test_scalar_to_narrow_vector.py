"""A scalar assigned to a vector of 8- or 16-bit integers gives each lane its value."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

_KERNEL = """
#include <metal_stdlib>
using namespace metal;
struct Pair { uint a; ushort2 s[2]; };
kernel void f(device const int* x [[buffer(0)]], device int* o [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    Pair p;
    p.s[0] = 2;
    p.s[1] = x[i];
    short2 q = x[i];
    q += 1;
    uchar4 c = 7;
    char3 d = x[i];
    c.yz = 300 & 255;
    o[4 * i] = p.s[0].x * 10 + p.s[0].y;
    o[4 * i + 1] = p.s[1].x + p.s[1].y;
    o[4 * i + 2] = q.x + q.y;
    o[4 * i + 3] = c.x + c.y * 100 + d.x + d.z;
}
"""


def _signed(value, bits):
    value &= (1 << bits) - 1
    return value - (1 << bits) if value >> (bits - 1) else value


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_values(tmp_path, target):
    x = [5, -3, 70000, 200]
    values = kernel_values(tmp_path, _KERNEL, target, [("i", x), ("i", [0] * 16)], 4)
    expected = []
    for value in x:
        expected += [
            22,
            2 * (value & 0xFFFF),
            2 * _signed(_signed(value, 16) + 1, 16),
            7 + 44 * 100 + 2 * _signed(value, 8),
        ]
    assert values[1] == expected
