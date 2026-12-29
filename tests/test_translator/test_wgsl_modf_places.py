"""``modf`` and ``frexp`` in WGSL output that write a member, an element or a component."""

import pytest

from tests.kernel_value_helpers import kernel_values

SOURCE = """#include <metal_stdlib>
using namespace metal;
struct Parts { float whole; int power; float3 lanes; };
kernel void run(device const float* in [[buffer(0)]], device float* out [[buffer(1)]]) {
  Parts parts;
  float list[2];
  int at = 0;
  out[0] = modf(in[0], parts.whole);
  out[1] = parts.whole;
  out[2] = frexp(in[1], parts.power) + float(parts.power);
  out[3] = modf(in[1], list[at++]) + float(at);
  out[4] = list[0];
  float3 rest = modf(float3(in[0], in[1], in[2]), parts.lanes);
  out[5] = rest.z + parts.lanes.y;
  out[6] = modf(in[2], parts.lanes.x);
  out[7] = parts.lanes.x;
}
"""


@pytest.mark.parametrize("target", ["wgsl", "vulkan"])
def test_values(tmp_path, target):
    values = kernel_values(
        tmp_path,
        SOURCE,
        target,
        [("f", [5.25, 6.5, 7.75]), ("f", [0.0] * 8)],
        1,
    )
    assert list(values[1]) == pytest.approx([0.25, 5, 3.8125, 1.5, 6, 6.75, 0.75, 7])
