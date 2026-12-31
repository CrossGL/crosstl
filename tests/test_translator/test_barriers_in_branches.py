"""A barrier in a branch that some invocations take is reached by all of them in targets that need it."""

import re

import pytest

import crosstl
from tests.test_translator.test_memory_views import _results
from tools.coverage import validators

KERNEL = """#include <metal_stdlib>
using namespace metal;
kernel void k(device float* o [[buffer(0)]], threadgroup float* m [[threadgroup(0)]],
              constant int& n [[buffer(1)]], uint l [[thread_index_in_threadgroup]]) {
  float s = l;
  if (CONDITION) {
    const int at = l / 2;
    m[at] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s += m[at ^ 1];
  } ELSE
  o[l] = s;
}
"""


def _translate(tmp_path, target, condition, otherwise=""):
    path = tmp_path / "k.metal"
    path.write_text(KERNEL.replace("CONDITION", condition).replace("ELSE", otherwise))
    code = crosstl.translate(str(path), backend=target, format_output=False)
    if target == "wgsl" and validators.command("naga"):
        result = validators.validate("wgsl", code, "compute")
        assert result.accepted, result.log
    return re.sub(r"\s+", " ", code)


def test_the_branch_closes_before_the_barrier(tmp_path):
    code = _translate(tmp_path, "wgsl", "(l & 1) == 0", "else { s = 5; }")
    assert re.search(
        r"var taken: bool = \(\(l & 1\) == 0\); var at: i32 = 0; if \(taken\) \{ at = [^;]*; m\[at\] = s; \} "
        r"else \{ s = [^;]*; \} workgroupBarrier\(\); if \(taken\) \{ s \+= m\[\(at \^ 1\)\]; \}",
        code,
    ), code


def test_a_condition_the_workgroup_shares_keeps_the_branch(tmp_path):
    code = _translate(tmp_path, "wgsl", "n > 2")
    assert "taken" not in code


@pytest.mark.parametrize(
    "target", ["vulkan", "slang", "directx", "opengl", "cuda", "mojo"]
)
def test_the_other_targets_close_it_too(tmp_path, target):
    code = _translate(tmp_path, target, "(l & 1) == 0")
    assert "taken" in code


@pytest.mark.parametrize(
    "flags, taken", [("mem_none", False), ("mem_threadgroup", True)]
)
def test_a_subgroup_barrier_waits_for_the_workgroup_in_wgsl(
    tmp_path, monkeypatch, flags, taken
):
    source = KERNEL.replace(
        "threadgroup_barrier(mem_flags::mem_threadgroup)",
        f"simdgroup_barrier(mem_flags::{flags})",
    )
    monkeypatch.setitem(globals(), "KERNEL", source)
    code = _translate(tmp_path, "wgsl", "(l & 1) == 0")
    # One that orders no memory has no effect to keep.
    assert ("taken" in code, "workgroupBarrier" in code) == (taken, taken)


def test_metal_keeps_the_branch(tmp_path):
    assert "taken" not in _translate(tmp_path, "metal", "(l & 1) == 0")


def test_an_early_return_in_a_kernel_with_subgroup_operations_reaches_the_barrier(
    tmp_path,
):
    path = tmp_path / "k.metal"
    path.write_text("""#include <metal_stdlib>
using namespace metal;
static void run(device float* o, threadgroup float* m, int n, uint l, uint lane) {
  float s = l;
  if (int(l) >= n) return;
  s += simd_shuffle_down(s, 1);
  if (lane == 0) { m[l] = s; threadgroup_barrier(mem_flags::mem_threadgroup); s = m[l]; }
  o[l] = s;
}
kernel void k(device float* o [[buffer(0)]], threadgroup float* m [[threadgroup(0)]],
              constant int& n [[buffer(1)]], uint l [[thread_index_in_threadgroup]],
              uint lane [[thread_index_in_simdgroup]]) { run(o, m, n, l, lane); }
""")
    code = crosstl.translate(str(path), backend="wgsl", format_output=False)
    flat = re.sub(r"\s+", " ", code)
    assert "} } workgroupBarrier(); if (still_running) { if (taken) {" in flat, code
    if validators.command("naga"):
        result = validators.validate("wgsl", code, "compute")
        assert result.accepted, result.log


LOOPS = """RWStructuredBuffer<uint> o : register(u0);
RWStructuredBuffer<uint> v : register(u1);
cbuffer C : register(b2) { uint limit; uint size; };
groupshared uint m[8];
void run(uint l, uint n, uint total) {
  uint blocks = total / 4, sum = 0;
  m[l] = 0;
  if (v[l] == 9) return;
  if (l < n) {
    uint left = total - blocks * 4;
    for (uint i = 0; i < blocks; ++i) {
      uint t = v[i * 4 + l % 4];
      m[l] = t + sum;
      GroupMemoryBarrierWithGroupSync();
      sum += m[(l + 1) % 8];
      GroupMemoryBarrierWithGroupSync();
    }
    if (left > 0) sum += 100;
  } else {
    sum = 7;
  }
  o[l] = sum + 1;
}
[numthreads(8, 1, 1)]
void main(uint l : SV_GroupIndex) { run(l, limit, size); }
"""


@pytest.mark.parametrize("target", ["vulkan", "opengl", "directx", "wgsl", "slang"])
def test_a_loop_in_a_branch_keeps_the_workgroup_together(tmp_path, target):
    values = [1, 2, 3, 4, 5, 9, 6, 7, 8, 10, 11, 12]
    out, *_ = _results(
        tmp_path, target, LOOPS, ".hlsl", [[0] * 8, values, [7, 9, 0, 0]]
    )
    taking = [lane < 7 and values[lane] != 9 for lane in range(8)]
    sums, shared = [0] * 8, [0] * 8
    for block in range(2):
        for lane in range(8):
            if taking[lane]:
                shared[lane] = values[block * 4 + lane % 4] + sums[lane]
        sums = [
            x + (shared[(lane + 1) % 8] if taking[lane] else 0)
            for lane, x in enumerate(sums)
        ]
    expected = [x + 101 for x in sums]
    expected[5], expected[7] = 0, 8
    assert out == expected


def test_a_loop_whose_length_the_branch_computes(tmp_path):
    source = LOOPS.replace("uint left =", "blocks += v[l]; uint left =")
    path = tmp_path / "k.hlsl"
    path.write_text(source)
    code = crosstl.translate(str(path), backend="opengl", format_output=False)
    assert "taken" not in code
    # WGSL counts the rounds of such a loop until no invocation goes on.
    code = crosstl.translate(str(path), backend="wgsl", format_output=False)
    assert "taken" in code and "uneven_rounds" in code
    if validators.command("naga"):
        result = validators.validate("wgsl", code, "compute")
        assert result.accepted, result.log


# MLX's steel_gather_mm_rhs: the size of a row's tile chooses one of four functions with barriers.
ARMS = """
#include <metal_stdlib>
using namespace metal;
template <bool wide> struct Align {};
template <bool wide>
void rounds(threadgroup uint* held, thread uint& sum, uint lane, constant uint& count, Align<wide>) {
  for (uint k = 0; k < count; k++) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wide) { held[lane] = lane + k; } else { held[lane] = 100 + lane; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum += held[lane] + (wide ? 1 : 2);
  }
}
kernel void run(constant uint& count [[buffer(0)]], device uint* o [[buffer(1)]], device uint* v [[buffer(2)]],
                uint lane [[thread_index_in_threadgroup]]) {
  threadgroup uint held[8];
  const uint size = v[lane];
  uint sum = 0;
  if (size == 0 && v[lane + 4] == 1) {
    rounds(held, sum, lane, count, Align<true>{});
  } else if (v[lane + 4] == 1) {
    rounds(held, sum, lane, count, Align<false>{});
  } else if (size == 2) {
    sum = 7;
  } else {
    sum += 1000;
    rounds(held, sum, lane, count, Align<true>{});
  }
  if (size == 9) { sum += 5; } else { threadgroup_barrier(mem_flags::mem_threadgroup); sum += 10000; }
  o[lane] = sum;
}
"""


HLSL_ARMS = """
StructuredBuffer<uint> count : register(t0);
RWStructuredBuffer<uint> o : register(u1);
RWStructuredBuffer<uint> v : register(u2);
groupshared uint held[4];
void rounds(inout uint sum, uint lane, bool wide) {
  for (uint k = 0; k < 2; k++) {
    GroupMemoryBarrierWithGroupSync();
    if (wide) { held[lane] = lane + k; } else { held[lane] = 100 + lane; }
    GroupMemoryBarrierWithGroupSync();
    sum += held[lane] + (wide ? 1 : 2);
  }
}
[numthreads(4, 1, 1)]
void main(uint lane : SV_GroupIndex) {
  uint size = v[lane];
  bool even = v[lane + 4] == 1;
  uint sum = 0;
  if (size == 0 && even) {
    rounds(sum, lane, true);
  } else if (even) {
    rounds(sum, lane, false);
  } else if (size == 2) {
    sum = 7;
  } else {
    sum += 1000;
    rounds(sum, lane, true);
  }
  if (size == 9) {
    sum += 5;
  } else {
    if (size == 3) {
      sum += 50;
    } else {
      GroupMemoryBarrierWithGroupSync();
      sum += 10000;
    }
  }
  o[lane] = sum;
}
"""


EARLY = """#include <metal_stdlib>
using namespace metal;
kernel void k(device float* o [[buffer(0)]], const device float* mask [[buffer(1)]],
              threadgroup float* m [[threadgroup(0)]], uint l [[thread_index_in_threadgroup]],
              uint lane [[thread_index_in_simdgroup]]) {
  if (mask[l] == 0.0f) {
    o[l] = -1.0f;
    return;
  }
  float s = l;
  if (l < 24) {
    for (int i = 0; i < 2; ++i) {
      threadgroup_barrier(mem_flags::mem_none);
      s += mask[l] * i;
    }
  }
  o[l] = simd_shuffle_down(s, 1) + lane;
}
"""


@pytest.mark.parametrize("target", ["directx", "opengl"])
def test_software_subgroups_converge_a_return_with_the_branches_behind_it(
    tmp_path, target
):
    path = tmp_path / "k.metal"
    path.write_text(EARLY)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "taken" not in code
