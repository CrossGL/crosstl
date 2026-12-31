"""Fold static Metal members without changing the type seen by a wave intrinsic."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

SOURCE = """#include <metal_stdlib>
using namespace metal;
struct Limits { static constant TYPE seed = EXPRESSION; };
struct Prefix { static constexpr constant TYPE identity = Limits::seed; };
kernel void scan(device TYPE *outData [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    TYPE x = outData[tid];
    outData[tid] = simd_shuffle_and_fill_up(x, Prefix::identity, 1);
}
"""


def _scan(scalar, expression):
    return SOURCE.replace("TYPE", scalar).replace("EXPRESSION", expression)


@pytest.mark.parametrize(
    "scalar,expression",
    [
        ("int", "metal::numeric_limits<int>::min()"),
        ("int32_t", "(-2147483647 - 1)"),
        ("int", "-2147483647"),
        ("uint", "uint(9)"),
        ("uint32_t", "metal::numeric_limits<uint32_t>::max()"),
        ("short", "short(-5)"),
        ("ushort", "ushort(22)"),
        ("long", "long(3)"),
        ("ulong", "ulong(7)"),
    ],
)
def test_static_member_has_the_wave_value_type(tmp_path, scalar, expression):
    path = tmp_path / "scan.metal"
    path.write_text(_scan(scalar, expression))
    code = crosstl.translate(str(path), backend="directx", format_output=False)
    assert "WaveReadLaneAt" in code
    if scalar in ("int", "int32_t", "uint", "uint32_t"):
        assert "2147483648ll" not in code


@pytest.mark.parametrize("target", ["directx", "vulkan"])
@pytest.mark.parametrize(
    "scalar,fmt,expected", [("int", "i", -(2**31)), ("uint", "I", 2**32 - 1)]
)
def test_first_lane_takes_the_identity(tmp_path, target, scalar, fmt, expected):
    member = "min" if scalar == "int" else "max"
    source = _scan(scalar, f"metal::numeric_limits<{scalar}>::{member}()")
    (data,) = kernel_values(tmp_path, source, target, [(fmt, [12345, 77])], 1)
    assert data == [expected, 77]
