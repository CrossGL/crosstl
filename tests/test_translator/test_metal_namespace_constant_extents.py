"""``metal::array`` members whose element count is a constant of a namespace."""

from __future__ import annotations

import pytest

import crosstl

KERNEL = """#include <metal_stdlib>
using namespace metal;
namespace lib { namespace limits {
constant constexpr unsigned rank = 4;
template <typename T, unsigned N> using array = ::metal::array<T, N>;
}}
namespace other { constant constexpr unsigned rank = 3; }
template <typename I = uint, unsigned N = lib::limits::rank>
struct Shape { ::lib::limits::array<I, ::lib::limits::rank> sizes; ::lib::limits::array<I, N> strides;
               metal::array<I, other::rank> extra; I count; };
template <typename I>
kernel void dims(device uint* o [[buffer(0)]], constant Shape<I>& shape [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {
    o[i] = shape.sizes[i % 4] + shape.strides[i % 4] + shape.extra[i % 3] + shape.count;
}
template [[host_name("dims_uint")]] kernel void dims<uint>(device uint*, constant Shape<uint>&, uint);
"""


@pytest.fixture(name="kernel")
def _kernel(tmp_path):
    path = tmp_path / "kernel.metal"
    path.write_text(KERNEL, encoding="utf-8")
    return str(path)


def test_the_constant_gives_the_extent(kernel):
    code = crosstl.translate(kernel, "crossgl", format_output=False)
    assert "uint[4] sizes;" in code
    assert "uint[4] strides;" in code
    assert "uint[3] extra;" in code


@pytest.mark.parametrize("target", ["opengl", "directx", "vulkan", "wgsl", "slang"])
def test_a_uniform_block_holds_the_arrays(kernel, target):
    code = crosstl.translate(kernel, target, format_output=False)
    assert "_u3a" not in code
