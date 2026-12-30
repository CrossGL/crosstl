"""A warp exchange in a ``switch`` in a branch that some warps take is reached by all threads of the block."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

SOURCE = """
__global__ void k(const int* a, int* o, const int* kind) {
  const int lane = threadIdx.x, warp = threadIdx.y;
  int v = a[lane] + 100 * warp;
  if (warp != 0) {
    switch (kind[0]) {
      case 0: { v = __shfl_sync(0xFFFFFFFF, v, 0) + lane; break; }
      case 1: case 4: v = __shfl_xor_sync(0xFFFFFFFF, v, 1); v += 1000; break;
      case 2: v = -v; break;
      case 3:
        for (int i = 1; i < 3; ++i) { int w = __shfl_xor_sync(0xFFFFFFFF, v, i); if (lane == i) v += w; }
        break;
      default: break;
    }
  }
  o[warp * 32 + lane] = v;
}
"""
A = [lane * lane for lane in range(32)]


def _expected(kind):
    first = list(A)
    second = [value + 100 for value in A]
    if kind == 0:
        second = [second[0] + lane for lane in range(32)]
    elif kind in (1, 4):
        second = [second[lane ^ 1] + 1000 for lane in range(32)]
    elif kind == 2:
        second = [-value for value in second]
    elif kind == 3:
        for i in (1, 2):
            second[i] += second[i ^ i]
    return first + second


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_each_case_has_its_values(tmp_path, target):
    size = {"threadgroup_size": [32, 2, 1]}
    for kind in range(6):
        buffers = [("i", A), ("i", [0] * 64), ("i", [kind])]
        out = kernel_values(
            tmp_path, SOURCE, target, buffers, 1, suffix=".cu", source_options=size
        )[1]
        assert out == _expected(kind), kind


VARYING = SOURCE.replace("switch (kind[0])", "switch (kind[lane & 1])")
LEAVING = SOURCE.replace("{ v = __shfl_sync(", "{ if (v > 3) break; v = __shfl_sync(")


@pytest.mark.parametrize("source", [VARYING, LEAVING])
def test_a_choice_that_differs_between_threads_is_refused(tmp_path, source):
    path = tmp_path / "k.cu"
    path.write_text(source)
    with pytest.raises(Exception, match="outside uniform control flow"):
        crosstl.translate(str(path), backend="directx", format_output=False)


HELPER = """
template <typename T> __device__ void row_values(T* q, const int* p, int kind) {
  switch (kind) {
    case 0: {
      int lane = threadIdx.x;
      T v = (lane == 0) ? (T)p[0] : (T)0.0f;
      v = __shfl_sync(0xFFFFFFFF, v, 0);
      q[lane] = v + (T)lane;
      break;
    }
    case 1: { q[threadIdx.x] = (T)p[threadIdx.x]; break; }
    default: break;
  }
}
__global__ void k(const int* a, float* o, const int* info) {
  __shared__ float m[128];
  const int kind = info[0], n = info[1];
  for (int row = 0; row < 2; ++row) {
    int w = threadIdx.y * 2 + row;
    m[w * 32 + threadIdx.x] = -1;
    if (w < n) { float* q = m + w * 32; row_values(q, a + w, kind); }
  }
  __syncthreads();
  for (int row = 0; row < 2; ++row) {
    int w = threadIdx.y * 2 + row;
    o[w * 32 + threadIdx.x] = m[w * 32 + threadIdx.x];
  }
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_helper_that_switches_on_its_parameter(tmp_path, target):
    size = {"threadgroup_size": [32, 2, 1]}
    source = [3 * i + 7 for i in range(40)]
    for kind, rows in (0, 3), (1, 1), (2, 4):
        buffers = [("i", source), ("f", [0.0] * 128), ("i", [kind, rows])]
        out = kernel_values(
            tmp_path, HELPER, target, buffers, 1, suffix=".cu", source_options=size
        )[1]
        filled = {
            0: lambda row, lane: source[row] + lane,
            1: lambda row, lane: source[row + lane],
            2: lambda row, lane: -1,
        }[kind]
        assert out == [
            filled(row, lane) if row < rows else -1
            for row in range(4)
            for lane in range(32)
        ], (kind, rows)
