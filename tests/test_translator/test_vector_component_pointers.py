"""Pointers to the components of a local vector, which functions of Metal programs take as arrays."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
KERNEL = """
kernel void go(const device float* s [[buffer(0)]], device float* d [[buffer(1)]]) {
%s
}
"""

# MLX's attention reduces the rows of a tile into the components of a vector this way.
ROWS = (
    """
template <typename T> struct Rows {
  static void reduce(const thread vec<T, 4>& in, thread T* out) {
    for (short i = 0; i < 2; i++) { out[i] = max(out[i], in[i * 2] + in[i * 2 + 1]); }
  }
};
template <typename T> struct Tile {
  vec<T, 4> parts[2];
  void rows(thread vec<T, 4>& values) const thread {
    auto pointer = (thread T*)(&values);
    for (short i = 0; i < 2; i++) { Rows<T>::reduce(parts[i], &pointer[i * 2]); }
  }
};
"""
    + KERNEL % """
  Tile<float> tile;
  tile.parts[0] = float4(s[0], s[1], s[2], s[3]);
  tile.parts[1] = float4(s[1], s[1], s[3], s[3]);
  float4 most = float4(4);
  tile.rows(most);
  d[0] = most.x; d[1] = most.y; d[2] = most.z; d[3] = most.w;
"""
)

STEPS = (
    """
inline float sum(const thread float* p, int n) {
  float total = 0;
  while (n-- > 0) { total = total * 2 + *p++; }
  return total;
}
inline void fill(thread int* p, int first) { p[0] = first; p[1] = first * 10; }
"""
    + KERNEL % """
  float4 whole = float4(s[0], s[1], s[2], s[3]);
  float3 back = float3(s[3], s[2], s[1]);
  float table[5] = {1, 1, 1, 1, 1};
  int3 numbers = int3(5);
  fill((thread int*)&numbers + 1, int(s[1]));
  d[0] = sum((const thread float*)&whole, 4);
  d[1] = sum((const thread float*)&whole + 2, 2);
  d[2] = sum((const thread float*)&back, 3);
  d[3] = sum(table, 5);
  d[4] = numbers.x * 1000 + numbers.y * 100 + numbers.z;
  thread float* p = (thread float*)&whole;
  p[int(s[0])] = 7; ++p; *p += 1;
  d[5] = whole.x * 1000 + whole.y * 100 + whole.z * 10 + whole.w;
"""
)


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_helper_writes_components_from_an_offset(tmp_path, target):
    buffers = [("f", [1.0, 2.0, 3.0, 4.0]), ("f", [0.0] * 4)]
    _read, written = kernel_values(tmp_path, HEADER + ROWS, target, buffers, 1)
    assert [*written] == [4.0, 7.0, 4.0, 8.0]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_pointers_step_over_components(tmp_path, target):
    buffers = [("f", [1.0, 2.0, 3.0, 4.0]), ("f", [0.0] * 6)]
    _read, written = kernel_values(tmp_path, HEADER + STEPS, target, buffers, 1)
    assert [*written] == [26.0, 10.0, 24.0, 31.0, 5220.0, 1834.0]


@pytest.mark.parametrize("target", ("directx", "opengl", "vulkan"))
def test_a_pointer_to_a_member_could_step_on_to_the_next_one(tmp_path, target):
    path = tmp_path / "kernel.metal"
    path.write_text(
        HEADER
        + STEPS.split("inline void fill")[0]
        + "struct Pair { float2 a, b; };"
        + KERNEL
        % "  Pair p = {float2(s[0]), float2(s[1])}; d[0] = sum((const thread float*)&p.a, 4);"
    )
    with pytest.raises(ValueError, match="pointer"):
        crosstl.translate(str(path), backend=target)
