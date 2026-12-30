"""Metal templates that call themselves behind ``if constexpr``."""

import pytest

from tests.kernel_value_helpers import kernel_values

TARGETS = ("vulkan", "directx", "opengl", "wgsl", "slang")
SOURCE = """
#include <metal_stdlib>
using namespace metal;
template <int start, int stop> void add(thread float* values) {
    if constexpr (start < stop) {
        values[start] += start + 1;
        add<start + 1, stop>(values);
    }
}
template <int start, int stop, typename F> void times(F f) {
    if constexpr (start < stop) {
        f(start);
        times<start + 1, stop, F>(f);
    }
}
template <int n> int factorial() {
    if constexpr (n <= 1) { return 1; } else { return n * factorial<n - 1>(); }
}
template <int n, int m> int divisor() {
    if constexpr (m == 0) { return n; } else { return divisor<m, n % m>(); }
}
template <int n, typename T> T power(T x) {
    constexpr int rest = n / 2;
    if constexpr (n == 0) return T(1);
    else if constexpr (n % 2 == 1) { return x * power<n - 1>(x); }
    else { T y = power<rest>(x); return y * y; }
}
template <uint bits> uint reversed(uint x) {
    if constexpr (bits > 1) {
        constexpr uint half_bits = bits / 2;
        uint low = reversed<half_bits>(x & ((1u << half_bits) - 1));
        return (low << half_bits) | reversed<half_bits>(x >> half_bits);
    }
    return x;
}
template <typename T, int n> T halved(T x) {
    using value_type = T;
    if constexpr (is_floating_point_v<value_type> && n > 0) { return halved<T, n - 1>(x / 2); }
    else if constexpr (is_same<T, int>::value && n > 0) { return halved<T, n - 1>(x >> 1); }
    else { return x; }
}
template <int n> struct Steps {
    float k;
    template <int i> float sum() const {
        if constexpr (i < n) { return k * i + sum<i + 1>(); } else { return 0; }
    }
    template <int i> float from(float x) const {
        if constexpr (i > 0) { return this->template from<i - 1>(x + k); }
        return x;
    }
};

kernel void recursion(device float* out [[buffer(0)]], const device float* in [[buffer(1)]]) {
    float2 v = float2(in[0], in[1]);
    float values[4] = {0, 0, 0, 0};
    add<0, 3>(values);
    times<0, 3>([&](int i) { values[i] += 10 * i + v.x; });
    out[0] = values[0]; out[1] = values[1]; out[2] = values[2]; out[3] = values[3];
    out[4] = factorial<5>();
    out[5] = divisor<12, 18>();
    out[6] = power<5>(v.y);
    out[7] = power<10>(v).y;
    out[8] = power<0>(v.y);
    out[9] = reversed<8>(uint(v.x));
    Steps<4> steps{v.y};
    out[10] = steps.sum<0>();
    out[11] = steps.template from<3>(v.x);
    out[12] = halved<float, 3>(v.y);
    out[13] = halved<int, 2>(int(v.y) * 8);
}
"""
EXPECTED = [2, 13, 24, 0, 120, 6, 32, 1024, 1, 128, 12, 7, 0.25, 4]


@pytest.mark.parametrize("target", TARGETS)
def test_the_discarded_call_ends_the_recursion(tmp_path, target):
    out, _ = kernel_values(
        tmp_path,
        SOURCE,
        target,
        [("f", [0.0] * len(EXPECTED)), ("f", [1.0, 2.0])],
        groups=1,
    )
    assert list(out) == [float(value) for value in EXPECTED]
