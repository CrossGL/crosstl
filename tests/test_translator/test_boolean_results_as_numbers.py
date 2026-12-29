"""The result of ``isnan``, ``any`` and their like kept in a number, which C++ converts and WGSL does not."""

import pytest

from tests.kernel_value_helpers import kernel_values

SOURCE = """#include <metal_stdlib>
using namespace metal;
kernel void classes(device float* x [[buffer(0)]], device int* o [[buffer(1)]]) {
    float2 pair = float2(x[0], x[1]);
    o[0] = isnan(x[0]);
    int count = isinf(x[1]);
    count += isfinite(x[2]);
    o[1] = count;
    o[2] = signbit(x[2]);
    o[3] = any(isnan(pair));
    o[4] = all(isnan(pair));
    uint2 lanes = uint2(isinf(pair));
    o[5] = lanes.x + 2 * lanes.y;
    float weight = 1.0f - isnan(x[2]);
    o[6] = int(weight * 8.0f);
}
"""


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl", "slang"])
def test_boolean_results_convert_to_numbers(tmp_path, target):
    values = kernel_values(
        tmp_path,
        SOURCE,
        target,
        [("f", [float("nan"), float("inf"), -2.0]), ("i", [0] * 7)],
        1,
    )
    assert list(values[1]) == [1, 2, 1, 1, 0, 2, 8]
