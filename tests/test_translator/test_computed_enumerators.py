"""Enumerators whose values are computed from other enumerators, in each target.

The expected values are those that C++ gives the enumerators ([dcl.enum]p2).
"""

import pytest

from tests.kernel_value_helpers import kernel_values

SOURCE = """
enum { SMALL = 3, LARGE = SMALL << 2, NEXT, NOT = ~SMALL, HALF = (LARGE + 1) / 2, REST = -7 % 4 };
enum class Mode : int { First = LARGE | 1, Second = First + 2 };
__global__ void k(float* o) { o[0] = LARGE; o[1] = NEXT; o[2] = NOT; o[3] = HALF; o[4] = REST; o[5] = (int)Mode::Second; Mode m = Mode::First; switch (m) { case Mode::First: o[6] = 1; break; default: o[6] = 2; } }
"""


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("target", ["opengl", "vulkan", "directx", "wgsl"])
def test_values_equal_cpp(tmp_path, target, suffix):
    buffers = [("f", [0.0] * 7)]
    values = kernel_values(tmp_path, SOURCE, target, buffers, 1, suffix=suffix)
    assert list(values[0]) == [12, 13, -4, 6, -3, 15, 1]
