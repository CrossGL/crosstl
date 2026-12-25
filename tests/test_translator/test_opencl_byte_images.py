"""What OpenCL C image filters over byte buffers need: rounding conversions and pointers to byte structures."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

ROUNDING = """
kernel void k(global const float* v, global int* o) {
  o[0] = convert_int_rte(v[0]);
  o[1] = convert_int_sat_rte(v[1]);
  o[2] = convert_uchar_sat_rte(v[2]);
  vstore3(convert_int3_rte(vload3(1, v)), 1, o);
}
"""
POINTER = """
typedef struct __attribute__((packed)) { uchar r, g, b; } rgb8;
kernel void k(global rgb8* out, int2 size) {
  int2 p = (int2)(get_global_id(0), get_global_id(1));
  global rgb8* q = out + p.y * size.x + p.x;
  q->r = 7;
  q->b = q->g + p.x;
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_conversions_round_to_even(tmp_path, target):
    values = [2.5, 3e10, 300.5, 0.5, 1.5, -2.5]
    _, rounded = kernel_values(
        tmp_path,
        ROUNDING,
        target,
        [("f", values), ("i", [9] * 6)],
        1,
        suffix=".cl",
    )
    assert list(rounded) == [2, 2147483647, 255, 0, 2, -2]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_pointer_writes_the_bytes_of_a_structure(tmp_path, target):
    # Slang and Rust store bytes without being asked.
    options = {} if target in {"slang", "rust"} else {"narrow_buffer_layout": "source"}
    stored, _ = kernel_values(
        tmp_path,
        POINTER,
        target,
        [("B", list(range(12))), ("i", [2, 2])],
        4,
        suffix=".cl",
        **options,
    )
    assert list(stored) == [7, 1, 1, 7, 4, 5, 7, 7, 9, 7, 10, 13]
