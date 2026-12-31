"""Loops around a workgroup barrier whose rounds WGSL takes for uneven (``semantics/uneven_loops.py``)."""

import pytest

from tests.test_translator.test_memory_views import _results
from tests.test_translator.test_pytorch_kernel_forms import METAL, TARGETS, _translate
from tools.coverage import validators

# llama.cpp's kernel_rwkv_wkv6_f32 starts and ends its counter at the lane.
OFFSETS = METAL + """
kernel void run(constant uint* v [[buffer(0)]], device uint* o [[buffer(1)]], uint lane [[thread_index_in_threadgroup]]) {
  threadgroup uint held[8];
  const uint width = 4;
  const uint first = v[0] * width + lane;
  const uint last = (v[0] + 2) * width + lane;
  uint sum = 0;
  for (uint at = first; at < last; at += width) {
    held[lane] = v[at];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum += held[0] + at;
  }
  o[lane] = sum;
}
"""

# llama.cpp's kernel_solve_tri_f32 skips the lanes past the last column.
CONTINUES = METAL + """
kernel void run(constant uint* v [[buffer(0)]], device uint* o [[buffer(1)]], uint lane [[thread_index_in_threadgroup]]) {
  threadgroup uint held[8];
  for (int row = 0; row < 3; row++) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    held[lane] = v[row];
    if (lane >= v[3]) { o[1] += 1; continue; }
    if (lane + 1 >= v[3] + 1) continue;
    o[0] += held[lane];
  }
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_a_counter_with_an_offset_of_the_invocation(tmp_path, target):
    values = [[1, 0, 0, 0, 5, 0, 0, 0, 7], [0]]
    assert _results(tmp_path, target, OFFSETS, ".metal", values)[1] == [5 + 4 + 7 + 8]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("columns, expected", [(1, [14, 0]), (0, [0, 3])])
def test_a_continue_that_some_invocations_take(tmp_path, target, columns, expected):
    values = [[2, 4, 8, columns], [0, 0]]
    assert _results(tmp_path, target, CONTINUES, ".metal", values)[1] == expected


def test_the_counter_runs_without_the_offset(tmp_path):
    assert "at_even" in _translate(tmp_path, OFFSETS, "wgsl")


# Lanes that make their own number of rounds, as the SIMD groups of llama.cpp's attention kernels do.
ROUNDS = """
StructuredBuffer<uint> v : register(t0);
RWStructuredBuffer<uint> o : register(u1);
groupshared uint held[8];
void wait(uint lane, uint value) { held[lane] = value; GroupMemoryBarrierWithGroupSync(); }
[numthreads(8, 1, 1)]
void main(uint lane : SV_GroupIndex) {
  uint total = 0;
  LOOP
  o[lane] = total;
}
"""

FOR = """
  for (uint row = lane; row < 24; row += 5) {
    if (v[row] == 7) { continue; }
    if (v[row] == 9) { total += 1000; break; }
    uint pair[2];
    pair[0] = v[row];
    held[lane] = v[row];
    GroupMemoryBarrierWithGroupSync();
    total = total * 3 + held[lane];
    for (uint j = 0; j < 2; j++) {
      wait(lane, pair[0] + j);
      total += held[lane];
    }
    uint k = 0;
    while (k < row / 4) {
      held[lane] = k;
      GroupMemoryBarrierWithGroupSync();
      total += held[lane];
      k++;
    }
    if (lane == 3) continue;
    total += 1;
  }
"""

WHILE = """
  uint at = lane;
  if ((lane & 1) == 0) {
    do {
      held[lane] = v[at];
      GroupMemoryBarrierWithGroupSync();
      total += held[lane];
      if (total > 20) break;
      at++;
    } while (at < 9);
  }
  while (at < 12) { at += 3; wait(lane, at); total += held[lane] * 100; }
"""

WORDS = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 7, 7, 9, 3, 2, 3, 8, 4, 6, 2, 6, 4]


def _for(lane):
    total = 0
    for row in range(lane, 24, 5):
        if WORDS[row] == 7:
            continue
        if WORDS[row] == 9:
            return total + 1000
        total = total * 3 + 3 * WORDS[row] + 1 + sum(range(row // 4))
        total += lane != 3
    return total


def _while(lane):
    total, at = 0, lane
    while lane % 2 == 0:
        total += WORDS[at]
        if total > 20:
            break
        at += 1
        if at >= 9:
            break
    while at < 12:
        at += 3
        total += at * 100
    return total


@pytest.mark.parametrize("loop, expected", [(FOR, _for), (WHILE, _while)])
def test_every_invocation_waits_for_the_last_round(tmp_path, loop, expected):
    source = ROUNDS.replace("LOOP", loop)
    found = _results(tmp_path, "wgsl", source, ".hlsl", [WORDS, [0] * 8])
    assert found[1] == [expected(lane) for lane in range(8)]
    assert validators.validate(
        "wgsl", _translate(tmp_path, source, "wgsl", ".hlsl"), "compute"
    ).accepted


def test_a_loop_that_ends_together_counts_no_rounds(tmp_path):
    source = ROUNDS.replace(
        "LOOP", "for (uint i = 0; i < 4; i++) { wait(lane, i); total += held[lane]; }"
    )
    assert "uneven_rounds" not in _translate(tmp_path, source, "wgsl", ".hlsl")
