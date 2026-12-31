"""Constants of a module that a Metal program computes from booleans and numbers, among them function constants."""

import pytest

from tests.graphics_compile_helpers import GRAPHICS_TARGETS, compiled
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

TARGETS = [
    target
    for target in ("directx", "opengl", "vulkan", "wgsl", "slang")
    if target in VALUE_TARGETS
]
KERNEL = """
#include <metal_stdlib>
using namespace metal;
constant uint MODE%s;
constant uint OTHER%s;
constant bool BLENDS = MODE != OTHER || MODE;
constant bool MISSING = !MODE;
constant bool PLAIN = MODE;
constant uint PICK = MODE ? 3 : 4;
constant uint COUNT = 1 + BLENDS + MISSING;
constant float SHARE = 0.5f * PLAIN;
kernel void run(device uint* out [[buffer(0)]], const device uint* in [[buffer(1)]]) {
    out[0] = BLENDS;
    out[1] = MISSING;
    out[2] = PLAIN;
    out[3] = PICK;
    out[4] = COUNT;
    out[5] = BLENDS + 2 * MISSING + 4 * PLAIN + in[0];
    out[6] = SHARE * 8;
}
"""


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("mode", [0, 5])
def test_values(tmp_path, target, mode):
    source = KERNEL % (f" = {mode}", " = 0")
    out = kernel_values(tmp_path, source, target, [("I", [9] * 7), ("I", [10])], 1)[0]
    on = int(mode != 0)
    expected = [on, 1 - on, on, 3 if on else 4, 2, 10 + on + 2 * (1 - on) + 4 * on]
    assert list(out) == [*expected, 4 * on]


@pytest.mark.parametrize("target", GRAPHICS_TARGETS)
def test_function_constants(tmp_path, target):
    source = KERNEL % (" [[function_constant(0)]]", " [[function_constant(1)]]")
    assert compiled(tmp_path, source, target, ("compute",))
