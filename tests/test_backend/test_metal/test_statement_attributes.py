"""Attributes in front of statements, which change no result."""

import pytest

from tests.test_translator.test_memory_views import _results

SOURCE = """#include <metal_stdlib>
using namespace metal;
kernel void run(device int* o [[buffer(0)]]) {
    [[clang::loop(unroll)]] for (int i = 0; i < 4; ++i) {
        int r = 0;
        switch (o[i]) {
        case 0: r += 1; [[fallthrough]];
        case 1: { r += 2; } [[clang::fallthrough]];
        case 2: r *= 3; break;
        default: r = 7;
        }
        if (r > 3) [[likely]] { r += 1; } else [[unlikely]] r -= 1;
        [[maybe_unused]] int z = r;
        o[i] = r;
    }
}
"""


@pytest.mark.parametrize("target", ["vulkan", "opengl"])
def test_statement_attributes_are_read(tmp_path, target):
    words = _results(tmp_path, target, SOURCE, ".metal", [[0, 1, 2, 3]])[0]
    assert words == [10, 7, (1 << 32) - 1, 8]
