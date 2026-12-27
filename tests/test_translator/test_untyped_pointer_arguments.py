"""A pointer passed to a ``void*`` parameter converts to it, as C and C++ convert every pointer to data."""

import struct

import pytest

from tests.test_translator.test_memory_views import _results

KERNEL = """#include <metal_stdlib>
using namespace metal;
struct Block { uint8_t scales[4]; union { struct { half d; half dmin; }; half2 both; }; };
void sum(device const void* from, device float* o, int64_t bytes, uint i) {
  device const Block* blocks = (device const Block*)from + 1;
  device const half* steps = &blocks[i].d;
  float total = 0;
  for (int r = 0; r < 2; r++) { total += steps[0] * 2.0f + steps[1]; steps += bytes / 2; }
  o[i] = total + blocks[i].scales[1];
}
kernel void run(device const char* x [[buffer(0)]], device float* o [[buffer(1)]],
                device const int* ids [[buffer(2)]]) {
  sum(x + ids[0], o, sizeof(Block), 0);
}
"""


@pytest.mark.parametrize("target", ["vulkan", "slang", "wgsl"])
def test_a_char_pointer_passed_as_an_untyped_one_keeps_its_bytes(tmp_path, target):
    def block(scale, first, second):
        return struct.pack("<4B2e", 0, scale, 0, 0, first, second)

    data = b"".join(block(n, n + 0.5, 10.0 * n) for n in range(5))
    words = list(struct.unpack("<10I", data))
    _, results, _ = _results(
        tmp_path, target, KERNEL, ".metal", [words, [0] * 4, [8, 0, 0, 0]]
    )
    total = struct.unpack("<f", struct.pack("<I", results[0]))[0]
    assert total == (2.5 * 2 + 20) + (3.5 * 2 + 30) + 2
