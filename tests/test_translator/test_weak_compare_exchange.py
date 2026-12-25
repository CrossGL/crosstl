"""Metal's weak compare-exchange, whose expected value is written back, in the languages without one."""

import pytest

import crosstl
from tests.test_translator.test_memory_views import _results

SOURCE = """#include <metal_stdlib>
using namespace metal;
kernel void k(device atomic_uint* o [[buffer(0)]], device uint* r [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
  uint e = 5;
  bool stored = atomic_compare_exchange_weak_explicit(&o[0], &e, 9u, memory_order_relaxed, memory_order_relaxed);
  r[0] = stored ? 1 : 0;
  r[1] = e;
  while (!atomic_compare_exchange_weak_explicit(&o[0], &e, e + 10, memory_order_relaxed, memory_order_relaxed)) {
    r[2] += 1;
  }
  uint f = 100;
  uint rounds = 0;
  do {
    rounds++;
    if (rounds == 1) continue;
    r[3] += 1;
  } while (!atomic_compare_exchange_weak_explicit(&o[0], &f, f * 2, memory_order_relaxed, memory_order_relaxed));
  r[4] = rounds;
  uint g = 1;
  for (uint n = 0; !atomic_compare_exchange_weak_explicit(&o[1], &g, g + 1, memory_order_relaxed, memory_order_relaxed); n++) {
    r[5] = n + 1;
  }
  g = 0;
  atomic_compare_exchange_weak_explicit(&o[1], &g, 3u, memory_order_relaxed, memory_order_relaxed);
  r[6] = g;
}
"""


@pytest.mark.parametrize("target", ["vulkan", "slang"])
def test_the_expected_value_takes_the_old_one(tmp_path, target):
    memory, results = _results(tmp_path, target, SOURCE, ".metal", [[7, 40], [0] * 8])
    # 7 is no 5, 7 + 10 at once, then 17 instead of 100 in two rounds; 40 in two rounds, and 41 is no 0.
    assert memory == [34, 41]
    assert results == [0, 7, 0, 1, 2, 1, 41, 0]


@pytest.mark.parametrize("target", ["vulkan", "slang"])
def test_a_wgsl_exchange_translates(tmp_path, target):
    path = tmp_path / "exchange.wgsl"
    path.write_text(
        """@group(0) @binding(0) var<storage, read_write> o: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read_write> r: array<u32>;
@compute @workgroup_size(1) fn main() {
    let x = atomicCompareExchangeWeak(&o[0], 5u, 9u);
    if (x.exchanged) { r[0] = x.old_value; }
}
"""
    )
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "atomicCompareExchangeWeak" not in code
