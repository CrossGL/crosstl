"""Constructors and brace lists give values to the members of a Metal structure's unnamed members."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

SOURCE = """#include <metal_stdlib>
using namespace metal;
struct Item {
    struct { uint a; uint b; };
    union { float f; uint bits; };
    float w;
    Item(uint x, float y) : a(x), b(x + 1), f(y), w(y * 2) { b += 10; bits += 1u; }
};
struct Plain { struct { uint a; uint b; }; float w; };
kernel void k(device uint* o [[buffer(0)]]) {
    Item item(o[0], 1.0f);
    o[1] = item.a;
    o[2] = item.b;
    o[3] = item.bits;
    o[4] = uint(item.w);
    Plain nested = {{4, 5}, 6.0f};
    Plain flat = {7, 8, 9.0f};
    o[5] = nested.a * 100 + nested.b * 10 + uint(nested.w);
    o[6] = flat.a * 100 + flat.b * 10 + uint(flat.w);
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_unnamed_members_are_initialized(tmp_path, target):
    written = kernel_values(tmp_path, SOURCE, target, [("I", [3] + [0] * 6)], 1)[0]
    assert written == [3, 3, 14, 0x3F800001, 2, 456, 789]
