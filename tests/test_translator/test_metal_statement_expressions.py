"""Statement expressions, ``({ uint x = a; x + 1; })``, an extension of Clang that macros of Metal programs use."""

import pytest

from tests.graphics_compile_helpers import GRAPHICS_TARGETS, compiled
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

KERNEL = """
#include <metal_stdlib>
using namespace metal;
#define PUSH(list, value) ({ list[count] = (value); count++; })
#define LARGER(a, b) ({ uint a_ = (a); uint b_ = (b); a_ > b_ ? a_ : b_; })
kernel void run(device uint* result [[buffer(0)]], const device uint* words [[buffer(1)]]) {
    uint count = 0;
    for (uint i = 0; i < 3; ++i) { PUSH(result, i * 2); }
    if (words[0] > 3) PUSH(result, 7); else PUSH(result, 8);
    if (words[0] > 6) PUSH(result, 9); else PUSH(result, 10);
    result[5] = LARGER(count, 2u);
    result[6] = 10 + LARGER(result[5], words[1]) * 2;
    result[7] = LARGER(LARGER(words[0], 1u), 3u);
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_statement_expressions_compute_their_last_value(tmp_path, target):
    result, _words = kernel_values(
        tmp_path, KERNEL, target, [("I", [0] * 8), ("I", [5, 9])], 1
    )
    assert result == [0, 2, 4, 7, 10, 5, 28, 5]


@pytest.mark.parametrize("target", GRAPHICS_TARGETS)
def test_every_target_compiles_them(tmp_path, target):
    (code,) = compiled(tmp_path, KERNEL, target, ("compute",))
    assert "({" not in code
