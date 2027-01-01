"""A scene null test and a user function of its name can occur together."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

SOURCE = """shader Helpers {
    RWStructuredBuffer<int> data @set(0) @binding(0);
    bool is_null_instance_acceleration_structure(int x) { return x > 1; }
    bool is_null_primitive_acceleration_structure(int x) { return x == 1; }
    bool is_null_acceleration_structure(int x) { return x < 1; }
    int take() { int x = data[1]; data[1] = x + 1; return x; }
    @compute void run() {
        data[2] = is_null_instance_acceleration_structure(take()) ? 19 : 5;
        data[3] = is_null_primitive_acceleration_structure(data[1]) ? 23 : 7;
        data[4] = is_null_acceleration_structure(data[1] - 2) ? 29 : 11;
    }
}"""


@pytest.mark.parametrize("target", ["opengl", "slang", "vulkan", "wgsl"])
@pytest.mark.parametrize(
    "initial, expected", [(9, [10, 19, 7, 11]), (0, [1, 5, 23, 29])]
)
def test_user_calls_keep_their_arguments_and_results(
    tmp_path, target, initial, expected
):
    data = [("i", [-127, initial, 0, 0, 0, 211])]
    values = kernel_values(tmp_path, SOURCE, target, data, 1, suffix=".cgl")
    assert values[0] == [-127, *expected, 211]


def test_only_the_qualified_metal_scene_test_becomes_false(tmp_path):
    source = tmp_path / "overload.metal"
    source.write_text("""#include <metal_stdlib>
using namespace metal;
bool is_null_instance_acceleration_structure(int x) { return x > 1; }
kernel void run(device int* data [[buffer(0)]],
                raytracing::instance_acceleration_structure scene [[buffer(1)]]) {
    if (raytracing::is_null_instance_acceleration_structure(scene)) return;
    data[2] = is_null_instance_acceleration_structure(data[1]) ? 19 : 5;
}""")
    code = crosstl.translate(str(source), backend="slang", format_output=False)
    assert "if (false)" in code
    assert "is_null_instance_acceleration_structure(data.Load(1))" in code
