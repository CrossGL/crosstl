"""CUDA's warp functions in kernels whose block size the host chooses.

A block holds at most 1,024 threads, so the emulation's workgroup arrays have as many elements, and the lanes that
exist follow from the size that the host gives.
"""

import re
import struct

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
def test_a_shuffle_in_a_loop_of_uneven_length_stays_refused(tmp_path, target):
    source = SOURCE.replace(
        "int next =", "int next = v;\n  for (int j = 0; j < v; j++) next ="
    )
    with pytest.raises(ValueError, match="outside uniform control flow"):
        _translate(tmp_path, target, source)


FIRST_WARP = """
__global__ void k(const int* in, int* out) {
  int tid = threadIdx.x;
  int sum = in[tid];
  for (int offset = 16; offset > 0; offset >>= 1)
    sum += __shfl_xor_sync(0xffffffff, sum, offset);
  __shared__ int sums[32];
  if (tid % 32 == 0) sums[tid / 32] = sum;
  __syncthreads();
  out[tid] = -1;
  if (tid < 32) {
    int total = tid < blockDim.x / 32 ? sums[tid] : 0;
    for (int offset = 16; offset > 0; offset >>= 1)
      total += __shfl_xor_sync(0xffffffff, total, offset);
    out[tid] = total + __reduce_max_sync(0xffffffff, tid);
  }
}
"""


@pytest.mark.parametrize("target", sorted(VALUE_TARGETS))
def test_one_warp_of_the_block_may_shuffle_alone(tmp_path, target):
    values = [(5 * i) % 13 for i in range(128)]
    result = kernel_values(
        tmp_path,
        FIRST_WARP,
        target,
        [("i", values), ("i", [0] * 128)],
        1,
        suffix=".cu",
        source_options={"threadgroup_size": [128, 1, 1]},
    )
    assert result[1] == [sum(values) + 31] * 32 + [-1] * 96


HELPER = """
static __device__ int votes(const int* in, int limit) {
  int tid = threadIdx.x;
  if (tid >= limit) { return -1; }
  int seen = __popc(__ballot_sync(0xffffffff, in[tid] >= 0));
  return seen + 100 * __reduce_add_sync(0xffffffff, in[tid]);
}

__global__ void k(const int* in, int* out, const int* limits) {
  int result = 0;
  for (int i = 0; i < 2; i++) result = 100000 * result + votes(in, limits[i]);
  out[threadIdx.x] = result + (int)__any_sync(0xffffffff, threadIdx.x == 63);
}
"""


@pytest.mark.parametrize("target", sorted(VALUE_TARGETS))
def test_lanes_that_left_a_function_have_no_vote_in_it(tmp_path, target):
    values, limits = [i % 7 for i in range(64)], [40, 20]

    def votes(thread, limit):
        if thread >= limit:
            return -1
        warp = [i for i in range(limit) if i // 32 == thread // 32]
        return len(warp) + 100 * sum(values[i] for i in warp)

    result = kernel_values(
        tmp_path,
        HELPER,
        target,
        [("i", values), ("i", [0] * 64), ("i", limits)],
        1,
        suffix=".cu",
        source_options={"threadgroup_size": [64, 1, 1]},
    )
    assert result[1] == [
        100000 * votes(i, 40) + votes(i, 20) + (i >= 32) for i in range(64)
    ]


NESTED = """
static __device__ int total(int x) {
  for (int mask = 16; mask > 0; mask >>= 1) x += __shfl_xor_sync(0xffffffff, x, mask);
  return x;
}

static __device__ void rows(const int* in, int* out, const int n) {
  const int row = blockIdx.x * blockDim.z + threadIdx.z;
  if (row >= n) { return; }
  constexpr int warps = 4;
  const int* values = in + row * 128;
  int sum = values[32 * threadIdx.y + threadIdx.x];
  __shared__ int parts[2][warps - 1][32];
  if (threadIdx.y > 0) parts[threadIdx.z][threadIdx.y - 1][threadIdx.x] = sum;
  __syncthreads();
  if (threadIdx.y == 0) {
    for (int l = 0; l < warps - 1; ++l) sum += parts[threadIdx.z][l][threadIdx.x];
    sum = total(sum);
    if (threadIdx.x == 0) out[row] = sum;
  }
}

__global__ void k(const int* in, int* out, const int n) { rows(in, out, n); }
"""


@pytest.mark.parametrize("target", sorted(VALUE_TARGETS))
@pytest.mark.parametrize("rows", (1, 2))
def test_a_warp_reduces_what_the_others_shared(tmp_path, target, rows):
    values = [(5 * i) % 13 for i in range(256)]
    result = kernel_values(
        tmp_path,
        NESTED.replace("const int n)", "const int* counts)", 2)
        .replace("if (row >= n)", "if (row >= counts[0])")
        .replace("rows(in, out, n)", "rows(in, out, counts)"),
        target,
        [("i", values), ("i", [0] * 2), ("i", [rows])],
        1,
        suffix=".cu",
        source_options={"threadgroup_size": [32, 4, 2]},
    )
    sums = [sum(values[:128]), sum(values[128:])]
    assert result[1] == [total if row < rows else 0 for row, total in enumerate(sums)]


@pytest.mark.parametrize("target", ("metal", "directx", "opencl", "mojo", "opengl"))
def test_a_number_of_the_host_divides_no_warp(tmp_path, target):
    assert "__shfl" not in _translate(tmp_path, target, NESTED)


MATCH = """
__global__ void k(const float* in, unsigned* out) {
  float v = in[threadIdx.x];
  out[threadIdx.x] = __match_any_sync(0xffffffff, v);
}
"""


@pytest.mark.parametrize("target", sorted(VALUE_TARGETS))
def test_numbers_match_by_their_bits(tmp_path, target):
    values = [0.5 * (i % 5) for i in range(64)]
    result = kernel_values(
        tmp_path,
        MATCH,
        target,
        [("f", values), ("I", [0] * 64)],
        1,
        suffix=".cu",
        source_options={"threadgroup_size": [64, 1, 1]},
    )
    warps = [i // 32 * 32 for i in range(64)]
    assert result[1] == [
        sum(1 << lane for lane in range(32) if values[warp + lane] == values[i])
        for i, warp in enumerate(warps)
    ]


POINTERS = """
static __device__ int total(const int* p, int n) {
  int x = 0;
  for (int i = 0; i < n; i++) x += *p++;
  for (int mask = 16; mask > 0; mask >>= 1) x += __shfl_xor_sync(0xffffffff, x, mask);
  return x;
}

static __device__ void add(const unsigned* more, const int* in, int* out) {
  int i = threadIdx.x;
  out[i] = total(in + i, 2) + (int)more[i];
}

__global__ void k(const int* in, const int* more, int* out) {
  add((const unsigned*)more, in, out + 1);
}
"""


@pytest.mark.parametrize("target", sorted(VALUE_TARGETS))
def test_a_function_takes_pointers_into_buffers(tmp_path, target):
    values = [(5 * i) % 11 for i in range(33)]
    result = kernel_values(
        tmp_path,
        POINTERS,
        target,
        [("i", values), ("i", list(range(32))), ("i", [0] * 33)],
        1,
        suffix=".cu",
        source_options={"threadgroup_size": [32, 1, 1]},
    )
    total = sum(values[:32]) + sum(values[1:])
    assert result[2] == [0] + [total + i for i in range(32)]


COUNTED = """
__device__ constexpr int rounds(int size) { return size > 1 ? 2 : 1; }

__global__ void k(const int* in, int* out) {
  int i = threadIdx.x;
  int v = in[i];
  for (int j = 0; j < rounds(3); j++) v = __shfl_xor_sync(0xffffffff, v, 1 + j);
  out[i] = v;
}
"""


@pytest.mark.parametrize("target", sorted(VALUE_TARGETS))
def test_a_function_of_constants_counts_the_rounds(tmp_path, target):
    values = [3 * i for i in range(64)]
    buffers = [("i", values), ("i", [0] * 64)]
    options = {"source_options": {"threadgroup_size": [64, 1, 1]}}
    result = kernel_values(
        tmp_path, COUNTED, target, buffers, 1, suffix=".cu", **options
    )
    assert result[1] == [3 * (i ^ 3) for i in range(64)]


SCALED = """
enum Layout { PLAIN, SUMMED };
__global__ void k(const int* in, int* out, const int n) {
  int i = threadIdx.x;
  constexpr int lanes = SUMMED == PLAIN ? 4 : 2;
  if (i >= n) return;
  int v = in[i];
  for (int offset = lanes; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffff, v, offset);
  out[i] = v;
}
"""


@pytest.mark.parametrize("target", sorted(VALUE_TARGETS))
def test_an_enumerator_counts_the_rounds(tmp_path, target):
    source = SCALED.replace("const int n", "const int* n").replace("i >= n", "i >= *n")
    buffers = [("i", list(range(32))), ("i", [0] * 32), ("i", [16])]
    options = {"source_options": {"threadgroup_size": [32, 1, 1]}}
    result = kernel_values(
        tmp_path, source, target, buffers, 1, suffix=".cu", **options
    )
    assert result[1] == [16 * (i // 4) + 6 for i in range(16)] + [0] * 16


LARGEST = """
__global__ void k(const {type}* in, {type}* out) {{
  int i = threadIdx.x;
  {type} v = in[i];
  for (int mask = 16; mask > 0; mask >>= 1) {{
    {type} w = __shfl_xor_sync(0xffffffff, v, mask, 32);
    v = w > v ? w : v;
  }}
  out[i] = v;
}}
"""
_NUMBERS = [(37 * i) % 23 - 5.5 for i in range(64)]


def _brain_bits(number):
    return struct.unpack("<HH", struct.pack("<f", number))[1]


@pytest.mark.parametrize("target", tuple(VALUE_TARGETS))
def test_a_shuffle_moves_brain_floats(tmp_path, target):
    source = LARGEST.format(type="__nv_bfloat16")
    # GLSL and WGSL buffers hold 32-bit floating-point numbers in place of bfloat16.
    kind, stored = ("f", float) if target in ("opengl", "wgsl") else ("H", _brain_bits)
    buffers = [(kind, list(map(stored, _NUMBERS))), (kind, [0] * 64)]
    options = {"source_options": {"threadgroup_size": [64, 1, 1]}}
    values = kernel_values(tmp_path, source, target, buffers, 1, ".cu", **options)
    largest = [max(_NUMBERS[:32])] * 32 + [max(_NUMBERS[32:])] * 32
    assert values[1] == list(map(stored, largest))


@pytest.mark.parametrize("target", ("cuda", "hip"))
def test_a_native_shuffle_moves_the_bits_of_brain_floats(tmp_path, target):
    code = _translate(tmp_path, target, LARGEST.format(type="__nv_bfloat16"))
    words = " ".join(code.split())
    assert re.search(
        r"4294967295u?, (?:uint|static_cast<unsigned int>)\(v\), mask", words
    )
