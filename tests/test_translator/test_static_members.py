"""Static members of structures, which are constants and not part of a value."""

from __future__ import annotations

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tests.test_translator.test_memory_views import _results

SOURCE = """shader M {
    struct Item { static constant uint limit = 7; uint first; uint second; }
    generic<U> struct Limits { static constant U largest = max(); }
    compute { buffer Item* items; void main() { items[1].second = items[0].first + 1; } }
}"""


@pytest.mark.parametrize("target", ["vulkan", "wgsl", "slang"])
def test_a_static_member_takes_no_place_in_a_buffer(tmp_path, target):
    (words,) = _results(tmp_path, target, SOURCE, ".cgl", [[4, 0, 0, 0, 0, 0]])
    assert words == [4, 0, 0, 5, 0, 0]


METAL = """
#include <metal_stdlib>
using namespace metal;
struct Part {
    static constant constexpr const int N = 2;
    float3 offset;
    float scale[N];
};
struct Tile {
    static constant constexpr const int HALF = 4 / 2;
    float values[2];
    float bias;
    Part parts[HALF];
};
kernel void run(const device Tile* tiles [[buffer(0)]], device float* out [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {
    out[i] = tiles[i].values[1] * 1000 + tiles[i].bias * 100 + tiles[i].parts[1].scale[Part::N - 1] * 10 +
             tiles[i].parts[0].offset.y + Tile::HALF;
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_metal_static_constants_move_no_other_member(tmp_path, target):
    """``Tile`` has 80 bytes: 2 values, the bias and 2 parts of 32 bytes from byte 16."""
    tiles = [0.0] * 40
    for tile in range(2):
        at = 20 * tile
        tiles[at + 1], tiles[at + 2] = 1.0 + tile, 3.0 + tile
        tiles[at + 5], tiles[at + 17] = 5.0 + tile, 7.0 + tile
    _, out = kernel_values(tmp_path, METAL, target, [("f", tiles), ("f", [0.0] * 2)], 2)
    assert out == [1377.0, 2488.0]


UNIFORM = METAL.replace("const device Tile* tiles", "constant Tile& tile").replace(
    "tiles[i]", "tile"
)


@pytest.mark.parametrize(
    "target", ["cuda", "hip", "mojo", "opencl", "directx", "opengl", "vulkan", "wgsl"]
)
def test_no_target_makes_a_field_of_a_static_constant(tmp_path, target):
    source = tmp_path / "tile.metal"
    source.write_text(UNIFORM)
    code = crosstl.translate(str(source), backend=target, format_output=False)
    assert "HALF" not in code
