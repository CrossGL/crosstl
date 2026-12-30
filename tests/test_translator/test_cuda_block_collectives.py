"""``BlockScan`` and ``BlockReduce`` of CUB give each thread of a block the values that NVIDIA documents."""

import numpy
import pytest

import crosstl
from crosstl.backend.CUDA.block_collectives import BlockCollectiveError
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

THREADS = 70
OPTIONS = {"source_options": {"threadgroup_size": [THREADS, 1, 1]}}
VALUES = [(37 * i * i + 11 * i) % 101 - 40 for i in range(THREADS)]

SCANS = """
#include <cub/cub.cuh>
namespace {
template <typename T> __device__ T running(T value) {
  typedef cub::BlockScan<T, 70, cub::BLOCK_SCAN_MEMOIZE> Scan;
  __shared__ typename Scan::TempStorage storage;
  Scan scan(storage);
  T result;
  scan.InclusiveScan(value, result, cub::Max());
  return result;
}
}
__global__ void k(const int* x, int* sums, int* totals, int* lows, float* highs) {
  using BlockScan = cub::BlockScan<int32_t, 70>;
  __shared__ typename BlockScan::TempStorage temp_storage;
  const int id = threadIdx.x, value = x[id];
  int before, total, with;
  BlockScan(temp_storage).ExclusiveSum(value, before, total);
  BlockScan{temp_storage}.InclusiveSum(value + 1, with);
  sums[id] = before * 10000 + with;
  int low;
  BlockScan(temp_storage).ExclusiveScan(value, low, 5, cub::Min());
  lows[id] = low;
  highs[id] = running(value * 0.5f);
  if (id < 2) totals[id] = total;
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_block_scans_give_the_values_of_the_threads_before(tmp_path, target):
    empty = ("i", [0] * THREADS)
    buffers = [("i", VALUES), empty, ("i", [0, 0]), empty, ("f", [0.0] * THREADS)]
    _, sums, totals, lows, highs = kernel_values(
        tmp_path, SCANS, target, buffers, 1, suffix=".cu", **OPTIONS
    )
    x = numpy.array(VALUES)
    before = numpy.cumsum(x) - x
    assert sums == list(before * 10000 + numpy.cumsum(x + 1))
    assert totals == [x.sum()] * 2
    assert lows == [5, *numpy.minimum.accumulate(numpy.minimum(x, 5))[:-1]]
    assert highs == list(numpy.maximum.accumulate(x * 0.5))


REDUCTIONS = """
#include <cub/block/block_reduce.cuh>
__global__ void k(const int* x, int* y) {
  using Reduce = cub::BlockReduce<int, 7, cub::BLOCK_REDUCE_RAKING, 5, 2>;
  __shared__ Reduce::TempStorage first, second;
  const int id = threadIdx.x + 7 * (threadIdx.y + 5 * threadIdx.z);
  int sum = Reduce(first).Sum(x[id]);
  int high = Reduce(second).Reduce(x[id], cub::Max{});
  if (id == 0) { y[0] = sum; y[1] = high; }
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_block_reductions_give_the_first_thread_the_result(tmp_path, target):
    _, result = kernel_values(
        tmp_path,
        REDUCTIONS,
        target,
        [("i", VALUES), ("i", [0, 0])],
        1,
        suffix=".cu",
        source_options={"threadgroup_size": [7, 5, 2]},
    )
    assert result == [sum(VALUES), max(VALUES)]


@pytest.mark.parametrize("suffix, library", [(".cu", "cub"), (".hip", "hipcub")])
def test_hip_and_cuda_have_the_same_collectives(tmp_path, suffix, library):
    source = f"""
__global__ void k(const int* x, int* y) {{
  using Scan = {library}::BlockScan<int, 70>;
  __shared__ typename Scan::TempStorage storage;
  int before;
  Scan(storage).ExclusiveSum(x[threadIdx.x], before);
  y[threadIdx.x] = before;
}}
"""
    buffers = [("i", VALUES), ("i", [0] * THREADS)]
    _, result = kernel_values(
        tmp_path, source, "directx", buffers, 1, suffix=suffix, **OPTIONS
    )
    assert result == [0, *numpy.cumsum(VALUES)[:-1]]


@pytest.mark.parametrize(
    "call, reason",
    [
        (
            "Scan(storage).ExclusiveSum(items, items);",
            "'BlockScan::ExclusiveSum' for arrays of values",
        ),
        (
            "Scan(storage).InclusiveScan(v, v, [](int a, int b) { return a; });",
            "this call of 'BlockScan::InclusiveScan'",
        ),
        ("Scan().ExclusiveSum(v, v);", "a 'BlockScan' without storage"),
        ("cub::BlockRadixSort<int, 70> sort(storage);", "'cub::BlockRadixSort'"),
    ],
)
def test_other_collectives_are_refused_by_name(tmp_path, call, reason):
    path = tmp_path / "scan.cu"
    path.write_text(f"""
__global__ void k(int* y) {{
  using Scan = cub::BlockScan<int, 70>;
  __shared__ typename Scan::TempStorage storage;
  int items[2] = {{y[0], y[1]}}, v = y[2];
  {call}
  y[threadIdx.x] = items[1] + v;
}}
""")
    with pytest.raises(BlockCollectiveError, match=reason):
        crosstl.translate(str(path), backend="directx", format_output=False)
