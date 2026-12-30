"""Functions that take an array in constant memory: a table of the program, or a buffer."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

HELPERS = """#include <metal_stdlib>
using namespace metal;
constant float table[3] = {1, 2, 4};
constant float3 corners[2] = {float3(1), float3(3, 4, 5)};
float first(constant float (&t)[3]) { return t[0]; }
float both(constant float (&t)[3], uint i) { return first(t) + t[i % 3]; }
float third(constant float3 (&t)[2], uint i) { return t[i % 2].z; }
float copied(constant float (&t)[3]) { float c[3]; for (int i = 0; i < 3; i++) c[i] = t[i]; return c[2]; }
"""
KERNEL = """kernel void k(device float* o [[buffer(0)]], constant float (&b)[3] [[buffer(1)]],
              constant float3 (&c)[2] [[buffer(2)]], uint id [[thread_position_in_grid]]) {
  %s
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize(
    "body, expected",
    [
        ("o[0] = both(table, 2); o[1] = third(corners, 1);", [5.0, 5.0]),
        ("o[0] = both(b, 2); o[1] = third(c, 1);", [40.0, 7.0]),
        ("o[0] = both(table, 1) + both(b, 1); o[1] = copied(table);", [33.0, 4.0]),
        ("o[0] = third(corners, 0); o[1] = third(corners, 1) + third(c, 0);", [1, 8]),
    ],
)
def test_the_elements_are_read(tmp_path, target, body, expected):
    buffers = [
        ("f", [0.0, 0.0]),
        ("f", [10.0, 20.0, 30.0]),
        ("f", [1.0, 2.0, 3.0, 0.0, 5.0, 6.0, 7.0, 0.0]),
    ]
    written = kernel_values(tmp_path, HELPERS + KERNEL % body, target, buffers, 1)[0]
    assert written == expected


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_local_array_has_the_name_of_a_buffer(tmp_path, target):
    source = """#include <metal_stdlib>
using namespace metal;
constant float table[3] = {1, 2, 4};
float first(constant float* t) { return t[0]; }
float both(constant float* t, uint i) { return first(t) + t[i % 3]; }
float local(uint i) { const float3 c[2] = {float3(7), float3(8)}; return c[i % 2].x; }
kernel void k(device float* o [[buffer(0)]], constant float* b [[buffer(1)]],
              constant float3* c [[buffer(2)]], uint id [[thread_position_in_grid]]) {
  o[0] = both(table, 1) + both(b, 1); o[1] = local(id + 1) * 10 + c[id].x;
}
"""
    buffers = [("f", [0.0, 0.0]), ("f", [10.0, 20.0, 30.0]), ("f", [3.0, 0, 0, 0])]
    written = kernel_values(tmp_path, source, target, buffers, 1)[0]
    assert written == [33.0, 83.0]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_an_array_of_a_named_size_starts_at_zero(tmp_path, target):
    source = """#include <metal_stdlib>
using namespace metal;
constant int COUNT = 3;
kernel void k(device float* o [[buffer(0)]], uint id [[thread_position_in_grid]]) {
  int empty[COUNT] = {}; float started[COUNT] = {7};
  o[0] = empty[0] + empty[2] + 1; o[1] = started[0]; o[2] = started[1] + started[2];
}
"""
    (written,) = kernel_values(tmp_path, source, target, [("f", [9.0] * 3)], 1)
    assert written == [1.0, 7.0, 0.0]
