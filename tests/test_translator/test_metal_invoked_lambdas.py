"""Metal lambdas that the declaration of a variable calls at once."""

import pytest

from tests.kernel_value_helpers import kernel_values

TARGETS = ("vulkan", "directx", "opengl", "wgsl", "slang")
SOURCE = """
#include <metal_stdlib>
using namespace metal;

kernel void called(device float* out [[buffer(0)]], const device float* in [[buffer(1)]]) {
    float x = in[1];
    BODY
}
"""
CASES = {
    "constant": (
        "constexpr auto n = [](int k) { return k * 2; }(3); float a[n]; a[5] = x; out[0] = n + a[5];",
        [8],
    ),
    "captures": (
        "const int n = [](int k) { return k * 2; }(3); auto m = [&](float y) { return y + n; }(1); out[0] = n + m;",
        [13],
    ),
    "generic": (
        "const auto w = [](auto a, auto b) { return a + b; }(1, 2.5f); out[0] = w;",
        [3.5],
    ),
    "early": (
        "auto v = [&] { if (x > 5) { return float2(1, 2); } return float2(3, 4); }(); out[0] = v.x; out[1] = v.y;",
        [3, 4],
    ),
    "writes": (
        "auto old = [&](float y) { float before = x; x += y; return before; }(4); out[0] = old; out[1] = x;",
        [2, 6],
    ),
}


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("case", sorted(CASES))
def test_lambdas_called_at_once(tmp_path, target, case):
    body, wanted = CASES[case]
    buffers = [("f", [0.0] * 2), ("f", [1.0, 2.0])]
    source = SOURCE.replace("BODY", body)
    found = kernel_values(tmp_path, source, target, buffers, 1)[0]
    assert found[: len(wanted)] == wanted
