"""Programs whose pointer variables no HLSL or GLSL generator writes itself get their final form at the first try."""

import pytest

from crosstl import _crosstl as translator
from tests.kernel_value_helpers import kernel_values

ROWS = """
#include <metal_stdlib>
using namespace metal;

kernel void row_sums(
    device const float3* points [[buffer(0)]],
    device float* sums [[buffer(1)]],
    constant uint& length [[buffer(2)]],
    uint row [[thread_position_in_grid]]) {
  device const float3* first = points + row * length;
  float3 total = float3(0.0f);
  for (uint i = 0; i < length; ++i) {
    total += first[i];
  }
  sums[row] = total.x + 10.0f * total.y + 100.0f * total.z;
}
"""
CHOICE = """
#include <metal_stdlib>
using namespace metal;

inline uint third(device const uint* some, device const uint* others, uint state) {
  device const uint* chosen = (state == 2u) ? some : others;
  return chosen[state] + as_type<uint>(as_type<float>(chosen[2]));
}

kernel void pick(
    device const uint* some [[buffer(0)]],
    device const uint* others [[buffer(1)]],
    device uint* result [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
  result[i] = third(some, others, i + 1u);
}
"""


@pytest.fixture
def imports(monkeypatch):
    """The ``word_views`` argument of each import of a program."""
    asked, original = [], translator._target_program

    def counted(*arguments, **options):
        asked.append(options.get("word_views", False))
        return original(*arguments, **options)

    monkeypatch.setattr(translator, "_target_program", counted)
    return asked


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan"])
def test_a_pointer_into_padded_vectors(tmp_path, imports, target):
    points = [float(n % 4 != 3) * (n + 1) for n in range(24)]
    buffers = [("f", points), ("f", [0.0, 0.0]), ("I", [3])]
    values = kernel_values(tmp_path, ROWS, target, buffers, 2)
    expected = []
    for row in range(2):
        x, y, z = (
            sum(points[12 * row + 4 * i + lane] for i in range(3)) for lane in range(3)
        )
        expected.append(x + 10 * y + 100 * z)
    assert list(values[1]) == expected
    assert not any(imports)


@pytest.mark.parametrize("target", ["directx", "opengl"])
def test_a_pointer_to_one_of_two_buffers(tmp_path, imports, target):
    some, others = [5, 6, 7, 8], [50, 60, 70, 80]
    buffers = [("I", some), ("I", others), ("I", [0, 0, 0])]
    values = kernel_values(tmp_path, CHOICE, target, buffers, 3)
    assert list(values[2]) == [130, 14, 150]
    assert not any(imports)
