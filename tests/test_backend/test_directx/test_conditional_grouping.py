"""Grouping around assignments and nested tests survives the HLSL import."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

SOURCE = """
RWStructuredBuffer<int> values : register(u0);

[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint base = id.x * 6;
    int p = values[base];
    int m = 1;
    int a = p > 0 ? 3 : (m = 7);
    values[base] = a;
    values[base + 1] = m;
    int b = (m = p) ? 8 : 6;
    values[base + 2] = b;
    values[base + 3] = m;
    int c = (p > 0 ? false : true) ? 4 : 5;
    values[base + 4] = c;
    int d = p > 0 ? (m += 3) : p < 0 ? 9 : (m = 2);
    values[base + 5] = d;
}
"""


def test_crossgl_retains_the_assignment_and_test_boundaries(tmp_path):
    path = tmp_path / "choice.hlsl"
    path.write_text(SOURCE)
    code = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert "p > 0 ? 3 : (m = 7)" in code
    assert "(m = p) ? 8 : 6" in code
    assert "(p > 0 ? false : true) ? 4 : 5" in code
    assert "p > 0 ? (m += 3) : p < 0 ? 9 : (m = 2)" in code


@pytest.mark.parametrize("target", ["opengl", "directx", "vulkan"])
def test_condition_and_selected_assignment_keep_their_values(tmp_path, target):
    guards = [12345, -6789]
    inputs = [word for p in (-1, 0, 2) for word in (p, -1, -1, -1, -1, -1)]
    (actual,) = kernel_values(
        tmp_path, SOURCE, target, [("i", inputs + guards)], 3, suffix=".hlsl"
    )
    assert list(actual) == (
        [7, 7, 8, -1, 4, 9] + [7, 7, 6, 0, 4, 2] + [3, 1, 8, 2, 5, 5] + guards
    )
