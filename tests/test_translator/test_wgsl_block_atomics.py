"""WGSL's atomic subtraction and weak compare-exchange on the members of a storage buffer's structure."""

import pytest

from tests.test_translator.test_memory_views import _results

SOURCE = """struct Counters { alive: atomic<u32>, dead: atomic<i32>, hist: array<atomic<u32>, 4>, }
@group(0) @binding(0) var<storage, read_write> counters: Counters;
@compute @workgroup_size(4)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let r = atomicCompareExchangeWeak(&counters.alive, 0u, 7u);
  if (r.exchanged) { atomicStore(&counters.hist[3], r.old_value + 5u); }
  let q = atomicCompareExchangeWeak(&counters.hist[1], 3u, 7u);
  atomicSub(&counters.dead, i32(q.old_value) + 1);
  atomicSub(&counters.hist[0], 2u);
  var old = atomicLoad(&counters.hist[2]);
  loop {
    let s = atomicCompareExchangeWeak(&counters.hist[2], old, old * 2u + 1u);
    if s.exchanged { break; }
    old = s.old_value;
  }
}
"""


@pytest.mark.parametrize("target", ["vulkan", "opengl", "directx", "slang"])
def test_the_buffer_holds_the_same_values(tmp_path, target):
    (words,) = _results(tmp_path, target, SOURCE, ".wgsl", [[0] * 6])

    assert words == [7, 2**32 - 4, 2**32 - 8, 0, 15, 5]
