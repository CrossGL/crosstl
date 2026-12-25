"""``for (int j = 0, k = 3; ...)`` in programs whose structures, calls or wave functions are written another way."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

POINTER_MEMBER = """
#include <metal_stdlib>
using namespace metal;
struct Loader {
    const device float* src;
    int stride;
    float at(int i) const { return src[i * stride]; }
};
Loader moved(const device float* src, int by) { Loader loader = {src + by, 2}; return loader; }
kernel void sums(const device float* in [[buffer(0)]], device float* out [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {
    Loader loader = {in, 2};
    float sum = 0;
    for (int j = 0, k = 5; j < k; j++, k--) { sum += loader.at(j) * float(k); }
    for (int j = int(i), k = 1; j < 2; j++) { sum += 100 * moved(in, j).at(k); }
    out[i] = sum;
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_beside_the_pointers_of_a_structure(tmp_path, target):
    values = [float(value) for value in range(1, 9)]
    buffers = [("f", values), ("f", [0.0] * 2)]
    _in, out = kernel_values(tmp_path, POINTER_MEMBER, target, buffers, 2)
    first = values[0] * 5 + values[2] * 4 + values[4] * 3
    assert out == [first + 100 * (values[2] + values[3]), first + 100 * values[3]]


WARP = """
shader warp {
    int above(int value) { return __shfl_up_sync(0xffffffffu, value, 1); }
    compute {
        layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;
        void main(RWStructuredBuffer<int> out_ @buffer(0), uvec3 at @gl_LocalInvocationID) {
            uint i = at.x;
            int sum = int(i);
            for (int j = 0, k = 3; j < k; j++) { sum += above(sum); }
            buffer_store(out_, i, sum);
        }
    }
}
"""


@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl", "slang"])
def test_around_warp_functions(tmp_path, target):
    (out,) = kernel_values(tmp_path, WARP, target, [("i", [0] * 32)], 1, ".cgl")
    lanes = list(range(32))
    for _ in range(3):
        lanes = [v + lanes[max(lane - 1, 0)] for lane, v in enumerate(lanes)]
    assert out == lanes
