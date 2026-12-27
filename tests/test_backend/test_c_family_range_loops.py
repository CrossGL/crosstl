"""Range-based ``for`` loops of CUDA and HIP over arrays (C++17 [stmt.ranged])."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

KERNEL = """
struct Item { float a; float b; };
__global__ void k(float* o) {
  Item items[3] = {{1, 2}, {3, 4}, {5, 6}};
  float u[3] = {1.5f, 2.5f, 0.25f};
  int m[2][2] = {{1, 2}, {3, 4}};
  for (auto& item : items) item.a += 1.0f;
  for (const auto& item : items) o[0] += item.a;
  for (auto x : u) { x += 1.0f; o[1] += x; }
  for (int x : u) o[2] += x;
  for (const int& x : u) o[2] += x;
  for (float& x : u) x *= 2.0f;
  for (float x : u) o[3] += x;
  for (auto& row : m) for (int& e : row) e *= 2;
  for (auto v : m[1]) o[4] += v;
}
"""
SHARED = """
__global__ void k(float* o) {
  __shared__ float tile[2];
  tile[0] = o[0];
  tile[1] = o[1];
  float total = 0.0f;
  for (const auto& t : tile) total += t;
  o[2] = total;
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("suffix", (".cu", ".hip"))
def test_loops_bind_each_element(tmp_path, suffix, target):
    ((*values,),) = kernel_values(
        tmp_path, KERNEL, target, [("f", [0.0] * 5)], 1, suffix=suffix
    )
    assert values == [12.0, 7.25, 6.0, 8.5, 14.0]


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("suffix", (".cu", ".hip"))
def test_loops_read_shared_arrays(tmp_path, suffix, target):
    ((*values,),) = kernel_values(
        tmp_path, SHARED, target, [("f", [3.0, 4.0, 0.0])], 1, suffix=suffix
    )
    assert values == [3.0, 4.0, 7.0]
