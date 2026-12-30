"""Metal overloads that take a number or a reference to a changeable one."""

import pytest

from tests.kernel_value_helpers import kernel_values

TARGETS = ("vulkan", "directx", "opengl", "wgsl", "slang")
SOURCE = """
#include <metal_stdlib>
using namespace metal;
int bound(const thread float& x) { return 1; }
int bound(thread int& x) { x += 10; return 2; }
int number(float x) { return 1; }
int number(thread int& x) { x += 10; return 2; }
int unsigned_one(float x) { return 1; }
int unsigned_one(thread uint& x) { x += 10; return 2; }
int second(int a, float2 x) { return 1; }
int second(int a, thread int2& x) { x += 10; return 2; }
int stored(float x) { return 1; }
int stored(device int& x) { x += 10; return 2; }
struct Mix {
    float k;
    int bind(const thread float& x) const { return 1; }
    int bind(thread int& x) const { x += 10; return 2; }
};

kernel void references(
    device float* out [[buffer(0)]],
    device int* counts [[buffer(1)]],
    const device float* in [[buffer(2)]]
) {
    short s = 3;
    int i = 3;
    ushort u = 2;
    uint32_t w = 4;
    int2 pair = int2(1, 2);
    int values[2] = {1, 2};
    out[0] = bound(s); out[1] = bound(in[0]); out[2] = bound(i); out[3] = i;
    out[4] = number(s); out[5] = number(2); out[6] = number(i + 1); out[7] = number(i); out[8] = i;
    out[9] = unsigned_one(u); out[10] = unsigned_one(i); out[11] = unsigned_one(w); out[12] = w;
    out[13] = second(1, float2(pair)); out[14] = second(1, pair); out[15] = pair.y;
    out[16] = number(pair.x); out[17] = number(values[1]); out[18] = values[1];
    out[19] = stored(counts[1]); out[20] = stored(counts[0] + 1); out[21] = stored(i);
    Mix mix{0.5};
    out[22] = mix.bind(s); out[23] = mix.bind(i); out[24] = i;
}
"""
EXPECTED = [
    *(1, 1, 2, 13),
    *(1, 1, 1, 2, 23),
    *(1, 1, 2, 14),
    *(1, 2, 12),
    *(1, 2, 12),
    *(2, 1, 1),
    *(1, 2, 33),
]


@pytest.mark.parametrize("target", TARGETS)
def test_a_changeable_reference_takes_only_a_variable_of_its_type(tmp_path, target):
    out, counts, _ = kernel_values(
        tmp_path,
        SOURCE,
        target,
        [("f", [0.0] * len(EXPECTED)), ("i", [5, 6]), ("f", [1.0, 2.0])],
        groups=1,
    )
    assert list(out) == [float(value) for value in EXPECTED]
    assert list(counts) == [5, 16]
