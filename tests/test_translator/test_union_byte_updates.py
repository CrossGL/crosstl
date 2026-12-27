"""Updates of one byte of a union: refused by the targets that store unions as words, or written for each element."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

SOURCE = """
typedef union { float f; uint u; uchar4 b; } word;
__kernel void run(__global float* a, __global uint* out) {
    word v;
    v.f = a[0];
    v.b.x ^= 1;
    v.b.y += 200;
    v.b.y += 100;
    v.b.w--;
    uchar4 turned = v.b.wzyx;
    out[0] = v.u;
    out[1] = turned.x;
    for (v.u = 0; v.b.z < 3; v.b.z++) out[2] += 5;
    out[3] = v.u;
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_byte_of_a_union_is_updated(tmp_path, target):
    _, out = kernel_values(
        tmp_path, SOURCE, target, [("f", [1.0]), ("I", [0] * 4)], 1, suffix=".cl"
    )
    # 1.0f is 0x3F800000.
    assert out == [0x3E802C01, 0x3E, 15, 0x00030000]
