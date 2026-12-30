"""Buffers and variables of unions that are longer than their alignment, such as the 16 bytes of ``float[4]``."""

import struct

import numpy
import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

BLOCKS = """
union Scales { float whole[4]; half2 pairs[4]; half halves[8]; unsigned int words[4]; };
struct Block { int count; Scales scales; signed char values[8]; };
union Packet { unsigned long long wide; float parts[6]; unsigned char bytes[24]; };
__global__ void k(const Block* x, Block* y, Packet* p, float* z) {
  const int i = threadIdx.x;
  y[blockIdx.x].count = x[1].count + 1;
  y[blockIdx.x].scales.halves[i] = x[0].scales.whole[i / 2] + i % 2;
  y[blockIdx.x].values[i] = x[1].values[i] - 1;
  p[1].parts[i % 6] = i % 6;
  z[i] = i < 4 ? x[1].scales.whole[i] : x[0].scales.whole[i - 4];
}
"""


def _block(count, scales, values):
    return list(struct.unpack("<7I", struct.pack("<i4f8b", count, *scales, *values)))


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_buffer_holds_such_a_union(tmp_path, target):
    first, second = [1.5, 2.0, -3.0, 0.25], [4.0, 5.0, 6.0, 7.0]
    x = _block(3, first, range(8)) + _block(8, second, range(-4, 4))
    buffers = [("I", x), ("I", [0] * 7), ("I", [9] * 12), ("f", [0.0] * 8)]
    options = {"source_options": {"threadgroup_size": [8, 1, 1]}}
    _, y, packets, z = kernel_values(
        tmp_path, BLOCKS, target, buffers, 1, ".cu", **options
    )
    halves = numpy.array([first[i // 2] + i % 2 for i in range(8)], numpy.float16)
    assert y[0] == 9
    assert numpy.array(y[1:5], numpy.uint32).tobytes() == halves.tobytes()
    assert struct.unpack("<8b", struct.pack("<2I", *y[5:])) == tuple(range(-5, 3))
    assert packets[:6] == [9] * 6
    assert struct.unpack("<6f", struct.pack("<6I", *packets[6:])) == (0, 1, 2, 3, 4, 5)
    assert z == second + first


LOCALS = """
union Scales { float whole[4]; half2 pairs[4]; half halves[8]; };
__global__ void k(const float* x, unsigned int* y) {
  union { unsigned int words[3]; unsigned char bytes[12]; float parts[3]; } packed;
  Scales s;
  for (int i = 0; i < 3; ++i) packed.parts[i] = x[i];
  packed.bytes[7] ^= 0x80;
  for (int i = 0; i < 4; ++i) { s.pairs[i].x = __float2half(x[i]); s.pairs[i].y = __float2half(-x[i]); }
  for (int i = 0; i < 3; ++i) y[i] = packed.words[i];
  y[3] = __half_as_ushort(s.halves[5]);
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_local_variable_is_such_a_union(tmp_path, target):
    x = [1.0, 2.5, -4.0, 8.0]
    buffers = [("f", x), ("I", [0] * 4)]
    _, y = kernel_values(tmp_path, LOCALS, target, buffers, 1, ".cu")
    half = int(numpy.array(-x[2], numpy.float16).view(numpy.uint16))
    assert struct.pack("<3I", *y[:3]) == struct.pack("<3f", 1.0, -2.5, -4.0)
    assert y[3] == half
