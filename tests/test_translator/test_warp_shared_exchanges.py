"""CUDA warp shuffles of one value in a row, which share one exchange through workgroup memory."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

LANES = 32

# Three shuffles of ``v`` in a row, a write to ``v``, and one more.
SOURCE = """
__global__ void k(int* o, const int* a) {
  int v = a[threadIdx.x];
  int p = __shfl_sync(0xffffffff, v, threadIdx.x & 3);
  int q = __shfl_sync(0xffffffff, v, (threadIdx.x & 3) | 4);
  int r = __shfl_sync(0xffffffff, v, threadIdx.x < 16 ? 1 : 2);
  BETWEEN
  int s = __shfl_sync(0xffffffff, v, (threadIdx.x & 3) | 8);
  o[threadIdx.x] = p + 100 * q + 10000 * r + 1000000 * s;
}
"""

SHARED_WRITE = """
__global__ void k(int* o, const int* a) {
  int v = a[threadIdx.x], w = 2 * v;
  int p = __shfl_sync(0xffffffff, v, 1);
  int q = __shfl_sync(0xffffffff, w, 1);
  int r = __shfl_sync(0xffffffff, v, 2);
  o[threadIdx.x] = p + 100 * q + 10000 * r;
}
"""


def _options():
    return {"source_options": {"threadgroup_size": [LANES, 1, 1]}}


def _barriers(tmp_path, source):
    path = tmp_path / "barriers.cu"
    path.write_text(source)
    code = crosstl.translate(
        str(path), backend="directx", format_output=False, **_options()
    )
    return len(re.findall(r"GroupMemoryBarrierWithGroupSync\(\);", code))


@pytest.mark.parametrize(
    "between, barriers", [("", 2), ("v += 5;", 4), ("o[0] = v;", 4)]
)
def test_shuffles_of_one_value_share_their_exchange(tmp_path, between, barriers):
    assert _barriers(tmp_path, SOURCE.replace("BETWEEN", between)) == barriers


def test_two_values_in_turn_keep_their_own_exchanges(tmp_path):
    assert _barriers(tmp_path, SHARED_WRITE) == 6


@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl", "wgsl", "slang"])
@pytest.mark.parametrize("between, step", [("", 0), ("v += 5;", 5)])
def test_shared_exchanges_keep_the_values(tmp_path, between, step, target):
    values = [(7 * lane) % 32 for lane in range(LANES)]
    out = kernel_values(
        tmp_path,
        SOURCE.replace("BETWEEN", between),
        target,
        [("i", [0] * LANES), ("i", values)],
        1,
        suffix=".cu",
        **_options(),
    )[0]
    assert out == [
        values[lane & 3]
        + 100 * values[lane & 3 | 4]
        + 10000 * values[1 if lane < 16 else 2]
        + 1000000 * (values[lane & 3 | 8] + step)
        for lane in range(LANES)
    ]


@pytest.mark.parametrize("target", ["vulkan", "directx"])
def test_exchanges_of_two_values_in_turn_keep_the_values(tmp_path, target):
    values = [(5 * lane) % 32 for lane in range(LANES)]
    out = kernel_values(
        tmp_path,
        SHARED_WRITE,
        target,
        [("i", [0] * LANES), ("i", values)],
        1,
        suffix=".cu",
        **_options(),
    )[0]
    assert out == [values[1] + 200 * values[1] + 10000 * values[2]] * LANES
