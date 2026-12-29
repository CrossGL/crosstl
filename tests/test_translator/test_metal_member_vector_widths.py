"""A Metal tile member and its caller can use different names for the same row width."""

import pytest

import crosstl
from crosstl.backend.Metal.preprocessor import MetalPreprocessor, MetalStructMethodError
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

SOURCE = """#include <metal_stdlib>
using namespace metal;

struct Fragment {
    static constant constexpr short rows = 2;
};
struct Add {
    template <typename T> static constexpr T apply(T x, T y) { return x + y; }
};
template <typename T, short R, class Shape = Fragment>
struct Tile {
    using Shape_t = Shape;
    static constant constexpr short count = R * Shape_t::rows;
    T carry;
    template <typename Op>
    void reduce(thread metal::vec<T, count>& values) const thread {
        values[0] = Op::apply(values[1], carry);
    }
};
kernel void rowred(const device float* source [[buffer(0)]], device float* result [[buffer(1)]],
                   uint idx [[thread_position_in_grid]]) {
    using tile_t = Tile<float, 1>;
    tile_t tile;
    tile.carry = source[idx];
    constexpr short lanes = tile_t::count;
    metal::vec<float, lanes> first;
    first[0] = -3.0f;
    first[1] = 4.0f;
    tile.template reduce<Add>(first);
    metal::vec<float, lanes> second{0};
    second[1] = first[0];
    tile.template reduce<Add>(second);
    result[idx] = second[0];
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_row_width_survives_both_member_calls(tmp_path, target):
    values = [-5.0, 0.0, 1.5, 21.0]
    guard = [123.0, -132.0]
    buffers = [("f", values), ("f", [-1.0] * len(values) + guard)]
    read, written = kernel_values(tmp_path, SOURCE, target, buffers, len(values))
    assert read == values
    assert written == [2 * value + 4 for value in values] + guard


@pytest.mark.parametrize("rows, vector", [(1, "float2"), (2, "float4")])
def test_the_member_signature_and_locals_use_their_concrete_width(
    tmp_path, rows, vector
):
    path = tmp_path / "tile.metal"
    path.write_text(SOURCE.replace("Tile<float, 1>", f"Tile<float, {rows}>"))
    code = crosstl.translate(str(path), backend="metal", format_output=False)
    assert f"thread {vector}& values" in code
    assert f"{vector} first;" in code
    assert f"{vector} second =" in code
    assert "metal::vec" not in code


@pytest.mark.parametrize(
    "declaration",
    [
        "short lanes = short(idx);",
        "constexpr short lanes = unknown::count;",
        "constexpr short lanes = 8;",
    ],
)
def test_an_outer_constant_or_the_parameter_does_not_supply_a_missing_local_width(
    declaration,
):
    source = SOURCE.replace(
        "constexpr short lanes = tile_t::count;",
        "constexpr short lanes = 2; {\n    " + declaration,
    )
    source += "}\n"
    with pytest.raises(MetalStructMethodError, match="argument 'first'"):
        MetalPreprocessor().preprocess(source)


def test_shadowed_aliases_are_resolved_at_the_initializer():
    source = SOURCE.replace(
        "metal::vec<float, lanes> first;",
        """
    {
        using tile_t = Tile<float, 2>;
        constexpr short wide = tile_t::count;
        metal::vec<float, wide> extra;
        // metal::vec<float, wide> comment;
    }
    metal::vec<float, lanes> first;
""",
    )
    code = MetalPreprocessor().preprocess(source)
    assert "metal::vec<float, 4> extra;" in code
    assert "metal::vec<float, 2> first;" in code
    assert "metal::vec<float, wide> comment;" in code
