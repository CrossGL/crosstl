"""CUDA's warp functions in kernels whose block size the host chooses.

A block holds at most 1,024 threads, so the emulation's workgroup arrays have as many elements, and the lanes that
exist follow from the size that the host gives.
"""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values, run_code
from tools.coverage import validators

SOURCE = """
__global__ void k(const int* in, int* out) {
  int i = threadIdx.x;
  int v = in[i];
  int next = __shfl_down_sync(0xffffffff, v, 1);
  int first = __shfl_sync(0xffffffff, v, 0);
  int sum = __reduce_add_sync(0xffffffff, v);
  unsigned votes = __ballot_sync(0xffffffff, v > 3);
  out[i] = next + 10 * first + 100 * sum + 100000 * (int)(votes & 1);
}
"""
THREADS = 40
VALUES = [(7 * i) % 10 for i in range(THREADS)]


def _expected(i):
    warp = VALUES[i // 32 * 32 :][:32]
    lane = i % 32
    following = warp[lane + 1] if lane + 1 < len(warp) else VALUES[i]
    return following + 10 * warp[0] + 100 * sum(warp) + 100000 * (warp[0] > 3)


def _translate(tmp_path, target, source=SOURCE):
    path = tmp_path / "warp.cu"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", ("vulkan", "wgsl", "directx"))
def test_a_partial_last_warp_holds_the_lanes_that_exist(tmp_path, target):
    code = _translate(tmp_path, target)
    size = "crossgl_workgroup_size_x"
    pattern, sized = {
        "vulkan": (r"(= OpSpecConstant %\w+) 1\b", rf"\1 {THREADS}"),
        "wgsl": (rf"(override {size}: u32);", rf"\1 = {THREADS}u;"),
        "directx": (r"\A", f"#define CROSSGL_WORKGROUP_SIZE_X {THREADS}\n"),
    }[target]
    code, count = re.subn(pattern, sized, code, count=1)
    assert count == 1
    buffers = [("i", VALUES), ("i", [0] * THREADS)]
    values = run_code(tmp_path, VALUE_TARGETS[target], code, buffers, 1)
    assert values[1] == [_expected(i) for i in range(THREADS)]


@pytest.mark.parametrize(
    "target", ("rust", "mojo", "opencl", "slang", "metal", "opengl")
)
def test_every_target_without_warps_has_the_emulation(tmp_path, target):
    code = _translate(tmp_path, target)
    assert "__shfl" not in code and "1024" in code
    language = VALUE_TARGETS.get(target, target)
    if target == "metal" or validators.missing(language):
        return
    result = validators.validate(language, code, "compute")
    assert result.accepted, result.log


LEAVING = """
__global__ void k(const int* in, int* out) {
  int i = threadIdx.x;
  int v = in[i];
  out[i] = -1;
  if (v < 3) return;
  int sum = __reduce_add_sync(0xffffffff, v);
  int least = __reduce_min_sync(0xffffffff, v);
  int bits = __reduce_or_sync(0xffffffff, (unsigned)v);
  unsigned votes = __ballot_sync(0xffffffff, v > 5);
  int all = __all_sync(0xffffffff, v > 2);
  for (int s = 0; s < 3; s++) {
    sum += __reduce_add_sync(0xffffffff, v + s);
    if (v == 4 + s) return;
    out[i] = sum;
  }
  out[i] = sum + 1000 * least + 10000 * all + 100000 * (int)__popc(votes) + 10000000 * bits;
}
"""


def _values_after_leaving():
    """What a warp that lanes leave one after the other computes; a lane that returned counts for nothing."""
    out = [-1] * THREADS
    for first in range(0, THREADS, 32):
        running = {
            i: VALUES[i]
            for i in range(first, min(first + 32, THREADS))
            if VALUES[i] >= 3
        }
        total = sum(running.values())
        least = min(running.values())
        bits = 0
        for v in running.values():
            bits |= v
        votes = sum(v > 5 for v in running.values())
        for s in range(3):
            total += sum(v + s for v in running.values())
            running = {i: v for i, v in running.items() if v != 4 + s}
            for i in running:
                out[i] = total
        for i in running:
            out[i] = total + 1000 * least + 10000 + 100000 * votes + 10000000 * bits
    return out


@pytest.mark.parametrize("target", tuple(VALUE_TARGETS))
def test_a_lane_that_returned_counts_for_nothing(tmp_path, target):
    buffers = [("i", VALUES), ("i", [0] * THREADS)]
    options = {"source_options": {"threadgroup_size": [THREADS, 1, 1]}}
    values = kernel_values(tmp_path, LEAVING, target, buffers, 1, ".cu", **options)
    assert values[1] == _values_after_leaving()


@pytest.mark.parametrize("target", ("metal", "mojo"))
def test_barriers_that_wait_for_running_threads_need_no_other_help(tmp_path, target):
    code = _translate(tmp_path, target, LEAVING)
    assert "cgl_warp_running" in code and "still_running" not in code


def test_a_kernel_without_such_returns_keeps_no_flags(tmp_path):
    source = SOURCE.replace("int next =", "if (blockIdx.x > 3) return;\n  int next =")
    assert "cgl_warp_running" not in _translate(tmp_path, "metal", source)


@pytest.mark.parametrize("target", ("vulkan", "metal", "wgsl"))
def test_a_shuffle_that_only_some_warps_reach_stays_refused(tmp_path, target):
    source = SOURCE.replace("int next =", "int next = v;\n  if (v < 3) next =")
    with pytest.raises(ValueError, match="outside uniform control flow"):
        _translate(tmp_path, target, source)
