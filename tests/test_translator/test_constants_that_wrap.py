"""Integer constants that leave their type, in targets whose compilers evaluate and reject them."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
from tools.coverage import validators

SOURCE = """
__global__ void k(unsigned* o) {
    o[1] = o[0] & (0u - 1u);
    o[2] = (3 - 100u) ^ o[0];
    o[3] = 2166136261u * 16777619u;
    o[4] = o[0] + ((2 - 3u) << 3);
    int top = 1 << 31;
    o[5] = top;
    o[6] = -5u;
    unsigned hash = 2166136261u;
    hash ^= 7u;
    hash *= 16777619u;
    o[7] = hash;
}
"""
MASK = 0xFFFFFFFF
EXPECTED = [
    9,
    9,
    (3 - 100) & MASK ^ 9,
    2166136261 * 16777619 & MASK,
    1,
    1 << 31,
    -5 & MASK,
    (2166136261 ^ 7) * 16777619 & MASK,
]


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl", "rust"])
def test_wrapped_constants_have_the_sources_values(tmp_path, target):
    values = kernel_values(
        tmp_path,
        SOURCE,
        target,
        [("I", [9] + [0] * 7)],
        1,
        suffix=".cu",
        source_options={"threadgroup_size": [1, 1, 1]},
    )
    assert list(values[0]) == EXPECTED


@pytest.mark.parametrize("target", ["wgsl", "rust"])
def test_compilers_accept_wrapped_constants(tmp_path, target):
    path = tmp_path / "k.cu"
    path.write_text(SOURCE)
    code = crosstl.translate(str(path), backend=target)
    assert "4294967295" in code
    if validators.missing(target):
        pytest.skip(f"no {target} compiler")
    result = validators.validate(target, code, "compute")
    assert result.accepted, result.log


def test_only_functions_with_large_known_values_allow_overflow(tmp_path):
    path = tmp_path / "k.cu"
    path.write_text(
        "__global__ void k(unsigned* o) { unsigned n = 3u; n = n * 5u; o[0] = n; }"
    )
    assert "arithmetic_overflow" not in crosstl.translate(str(path), backend="rust")


NAMED = """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer B { int o[]; };
const uint HIGH = 0xffffffffu << 4;
const int SHIFT = 5;
const uint MASK = (~0u) << SHIFT;
uint seed = HIGH << 8;
void main() {
    o[0] = int(HIGH);
    o[1] = int(MASK);
    o[2] = int(seed);
    o[3] = int(2u | (~(2u * 31u) << (2u & 7u)));
    const uint all = ~0u;
    { const uint all = 1u; o[4] = int(all << SHIFT); }
    o[5] = int(all << SHIFT);
    o[6] = (-3 * 2) << 30;
    o[7] = 0x7fffffff + SHIFT;
    int SHIFT = o[8];
    o[8] = int(all << SHIFT);
}
"""
NAMED_VALUES = [-16, -32, -4096, 2 | -252, 32, -32, -(2**31), -(2**31) + 4, -2]


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl", "rust"])
def test_named_constants_wrap(tmp_path, target):
    values = kernel_values(
        tmp_path, NAMED, target, [("i", [0] * 8 + [1])], 1, suffix=".comp"
    )
    assert list(values[0]) == NAMED_VALUES
