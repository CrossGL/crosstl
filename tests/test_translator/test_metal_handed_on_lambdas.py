"""Lambdas that a function template hands on to another one."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

TARGETS = ("vulkan", "directx", "opengl", "wgsl", "slang")
SOURCE = """
#include <metal_stdlib>
using namespace metal;
struct Negate { float operator()(float x) const { return -x; } };

template <typename T, typename Op>
T apply(T a, Op op, int n = 2) { return op(a) * n; }
template <typename T, typename Op>
T nested(T a, Op op) { return apply(op(a), op) + apply<T, Op>(a, op, 1); }
template <typename T, typename Op>
T by_reference(T a, const thread Op& op) { return nested(a, op) + op(a); }
template <typename Op>
void each(uint n, Op op) { for (uint i = 0; i < n; ++i) op(i); }
template <typename Op>
void grid(uint2 n, Op op) { for (uint y = 0; y < n.y; ++y) each(n.x, op); }
template <typename T, typename Op>
T generic(T a, Op op) { return op(a) + T(op(int(3))); }
template <typename T, typename Op>
T hand_on(T a, Op op) { return generic(a, op); }

kernel void lambdas(device float* out [[buffer(0)]], const device float* in [[buffer(1)]]) {
    float2 v = float2(in[0], in[1]);
    auto twice = [](float x) { return x * 2.0f; };
    out[0] = apply(v.y, twice) + 10 * apply<float, decltype(twice)>(v.y, twice, 3);
    out[1] = nested(v.y, twice);
    out[2] = by_reference(v.y, [=](float x) { return x + v.x; });
    out[3] = nested(v.y, Negate{});
    float sum = 0;
    auto add = [&](float x) { sum += x; return sum; };
    out[4] = nested(v.x, add);
    out[5] = sum;
    float cells = 0;
    grid(uint2(3, 2), [&](uint i) { cells += in[i]; });
    out[6] = cells;
    out[7] = hand_on(v.y, [](auto x) { return x * 2; });
}
"""
EXPECTED = [
    8 + 120,
    16 + 4,
    # nested: (3 + 1) * 2 + 3
    11 + 3,
    4 - 2,
    # sum becomes 1, 2 and 3: 2 * 2 + 3
    7,
    3,
    12,
    4 + 6,
]


@pytest.mark.parametrize("target", TARGETS)
def test_a_function_template_hands_a_lambda_on(tmp_path, target):
    out, _ = kernel_values(
        tmp_path,
        SOURCE,
        target,
        [("f", [0.0] * len(EXPECTED)), ("f", [1.0, 2.0, 3.0, 4.0])],
        groups=1,
    )
    assert list(out) == [float(value) for value in EXPECTED]


def test_one_copy_serves_all_calls_with_a_lambda(tmp_path):
    path = tmp_path / "copies.metal"
    path.write_text("""
#include <metal_stdlib>
using namespace metal;
template <typename Op>
float apply(float a, Op op) { return op(a) + op(a + 1); }
kernel void k(device float* d [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    float s = d[i];
    auto scale = [&](float x) { return x * s; };
    d[i] = apply(1.0, scale) + apply(2.0, scale);
}
""")
    output = crosstl.translate(str(path), "metal", format_output=False)
    assert output.count("float apply_scale_lambda(") == 1
    assert output.count("apply_scale_lambda(") == 3
