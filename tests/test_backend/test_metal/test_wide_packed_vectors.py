"""Metal's packed vectors of 64-bit integers and of ``bfloat`` have the size of their elements."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

LOCALS = """
#include <metal_stdlib>
using namespace metal;

{name} twice(const {name} x) {{ return {name}(x + x); }}

kernel void k(device uint* o [[buffer(0)]], device const uint* n [[buffer(1)]]) {{
    {name} r = twice({name}(float(n[0])));
    r[0] += 1;
    o[0] = uint(r[0]);
    o[1] = uint(r[{last}]);
    o[2] = uint(sizeof({name}));
}}
"""

MEMBERS = """
#include <metal_stdlib>
using namespace metal;

struct Row { uint first; packed_half3 h; packed_long3 v; };

kernel void k(device uint* o [[buffer(0)]], device const Row* rows [[buffer(1)]]) {
    o[0] = uint(sizeof(Row));
    o[1] = uint(rows[1].v.y >> 32);
    o[2] = uint(rows[1].v[2]);
    o[3] = uint(rows[1].h.z);
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize(
    ("element", "size"), [("long", 8), ("ulong", 8), ("bfloat", 2)]
)
@pytest.mark.parametrize("width", [2, 3, 4])
def test_a_packed_vector_is_computed_with(tmp_path, target, element, size, width):
    source = LOCALS.format(name=f"packed_{element}{width}", last=width - 1)
    buffers = [("I", [0, 0, 0]), ("I", [3])]
    result = kernel_values(tmp_path, source, target, buffers, 1)[0]
    assert [*result] == [7, 6, size * width]


@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl"])
def test_members_of_a_buffer_have_no_padding(tmp_path, target):
    # Each row: a word, three halves, six bytes of padding, three longs.
    row = [1, 0x40004000, 0x4400, 0, 5, 0, 6, 9, 7, 0]
    buffers = [("I", [0] * 4), ("I", [0] * 10 + row)]
    result = kernel_values(tmp_path, MEMBERS, target, buffers, 1, dx_layout=True)[0]
    assert [*result] == [40, 9, 7, 4]
