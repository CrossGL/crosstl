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


POINTERS = """
#include <metal_stdlib>
using namespace metal;
kernel void walks(const device float* a [[buffer(0)]], const device float* b [[buffer(1)]],
                  device float* out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    float same = 0, other = 0;
    for (const device float *p = a + i, *q = b + i; p < a + i + 3; ++p, ++q) { same += *p * *q; }
    for (int j = 0, seen[2] = {3, 4}; j < 2; ++j) { other += seen[j] * a[i + j]; }
    for (const device float *p = a, *end = a + 3; p != end; ++p) { other += 100 * *p; }
    out[i] = same + 1000 * other;
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_each_variable_keeps_its_own_type(tmp_path, target):
    a, b = [1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]
    buffers = [("f", a), ("f", b), ("f", [0.0] * 2)]
    *_in, out = kernel_values(tmp_path, POINTERS, target, buffers, 2)
    expected = []
    for i in range(2):
        same = sum(x * y for x, y in zip(a[i : i + 3], b[i : i + 3]))
        other = 3 * a[i] + 4 * a[i + 1] + 100 * sum(a[:3])
        expected.append(same + 1000 * other)
    assert out == expected


TO_THE_END = """
#include <metal_stdlib>
using namespace metal;
kernel void sums(const device float* in [[buffer(0)]], device float* out [[buffer(1)]]) {
    float first = 0, second = 0;
    for (const device float *p = in, *q = in + 3; p != q; ++p) { first += *p; }
    for (const device float* p = in; p[0] > 0; ++p) { second += *p; }
    out[0] = first;
    out[1] = second;
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_the_variables_may_be_pointers(tmp_path, target):
    buffers = [("f", [1.0, 2.0, 4.0, 8.0, 0.0, 16.0]), ("f", [0.0] * 2)]
    assert kernel_values(tmp_path, TO_THE_END, target, buffers, 1)[1] == [7.0, 15.0]
