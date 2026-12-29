"""Template calls that update a scalar lane through a Metal thread pointer."""

import pytest

import crosstl
from crosstl.backend.Metal.preprocessor import MetalPreprocessor, MetalStructMethodError
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

POINTER = "auto ptr = (thread float*)(&channels);"
CALL = "Op::combine_at(&ptr[1], row[7]);"
SOURCE = """#include <metal_stdlib>
using namespace metal;
struct Add {
    template <typename T>
    static void combine_at(thread T* value, T increment) { value[0] += increment; }
};
struct Tile {
    float carry;
    template <typename Op>
    void reduce(thread float2& channels) const thread {
        metal::vec<float, 8> row = metal::vec<float, 8>(carry);
        row[7] = carry * 2.0f;
        auto ptr = (thread float*)(&channels);
        Op::combine_at(&ptr[1], row[7]);
    }
};
kernel void gather(const device float* source [[buffer(0)]], device float* result [[buffer(1)]],
                   uint idx [[thread_position_in_grid]]) {
    Tile tile;
    tile.carry = source[idx];
    float2 channels = float2(19.0f, -3.0f);
    tile.template reduce<Add>(channels);
    result[idx] = channels[1] - channels[0];
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_wide_lane_is_added_to_one_component_of_the_argument(tmp_path, target):
    values = [-13.0, 0.0, 3.5, 5.0]
    guard = [151.0, -83.0]
    buffers = [("f", values), ("f", [-1.0] * len(values) + guard)]
    read, written = kernel_values(tmp_path, SOURCE, target, buffers, len(values))
    assert read == values
    assert written == [2 * value - 22 for value in values] + guard


def test_metal_keeps_the_address_space_and_address_of_the_original_lane(tmp_path):
    path = tmp_path / "lanes.metal"
    path.write_text(SOURCE)
    code = crosstl.translate(str(path), backend="metal", format_output=False)
    assert "thread float* ptr = reinterpret_cast<thread float*>(&channels);" in code
    assert "Add__combine_at__float(&ptr[1]," in code


@pytest.mark.parametrize(
    "initializer",
    [
        "(float*)(&channels)",
        "(thread float*)(&channels) + 0",
        "(thread float*)(&channels), other = (thread float*)(&channels)",
    ],
)
def test_only_a_single_complete_address_space_cast_proves_the_pointer(initializer):
    source = SOURCE.replace(POINTER, f"auto ptr = {initializer};")
    with pytest.raises(MetalStructMethodError, match="argument '&ptr"):
        MetalPreprocessor().preprocess(source)


@pytest.mark.parametrize(
    "body",
    [
        f"{CALL} {POINTER}",
        f"{{ {POINTER} }} {CALL}",
        f"{POINTER} {{ auto ptr = (thread int*)(&channels); {CALL} }}",
    ],
)
def test_the_pointer_cannot_type_an_earlier_or_shadowed_call(body):
    source = SOURCE.replace(POINTER, "").replace(CALL, body)
    with pytest.raises(MetalStructMethodError, match="argument '&ptr"):
        MetalPreprocessor().preprocess(source)
