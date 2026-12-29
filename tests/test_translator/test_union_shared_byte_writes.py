"""Threads that write different bytes or halves of one word of a union in shared memory keep each other's writes.

``test_union_buffer_lane_writes.py`` covers the lanes of arrays in buffers. These kernels write the components of a
``uchar4``, reach the union through references and pointers of functions, and keep unions in threadgroup memory.
"""

import numpy
import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, run_code

INPUTS = [3, 200, 17, 99, 5, 6, 250, 1]
OLD = 0x44444444

SHARED = """
#include <metal_stdlib>
using namespace metal;
union U { float f; uchar4 b; half h[2]; uint w; };
struct Pixel { int n; U u; };
static void put(device U& u, uint lane, uchar v) { u.b[lane] = v; }
static void put_all(threadgroup U* t, uint i, half v) { t[i / 2].h[i % 2] = v; }
kernel void k(device const uint* x [[buffer(0)]], device U* y [[buffer(1)]], device Pixel* p [[buffer(2)]], device uint* z [[buffer(3)]],
              uint i [[thread_index_in_threadgroup]], uint3 n [[threads_per_threadgroup]]) {
  threadgroup U t[4]; threadgroup U s[2];
  put(y[i / 4], i % 4, uchar(x[i]));
  device U& own = p[i / 4].u;
  uint lane = i % 4;
  if (lane == 0) own.b.x = uchar(x[i]); else if (lane == 1) own.b.y = uchar(x[i] + 1); else if (lane == 2) own.b.z ^= uchar(x[i]); else own.b.w = 255;
  put_all(t, i, half(x[i]) * 0.5h);
  s[i / 4].b[i % 4] = uchar(x[i] * 2);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  z[i] = i < 4 ? t[i].w : s[i / 2 - 2].w;
}
"""

COMPONENTS = """
#include <metal_stdlib>
using namespace metal;
union U { float f; uchar4 b; half h[2]; uint w; };
kernel void k(device const uint* x [[buffer(0)]], device U* y [[buffer(1)]], device uint* z [[buffer(2)]], uint i [[thread_index_in_threadgroup]]) {
  if (i % 2 == 0) y[i / 2].b.xy = uchar2(uchar(x[i]), 7); else y[i / 2].b.zw += uchar2(uchar(x[i]), 9);
  U v; v.w = 0x01020304u;
  v.b.wx = v.b.xy;
  if (i > 3) v.b.rgb = uchar3(1, 2, 3);
  z[i] = v.w;
}
"""


def _run(tmp_path, source, target, buffers):
    path = tmp_path / "union.metal"
    path.write_text(source)
    options = {"threadgroup_size": [8, 1, 1]}
    code = crosstl.translate(
        str(path), backend=target, format_output=False, source_options=options
    )
    return [
        list(values)
        for values in run_code(tmp_path, VALUE_TARGETS[target], code, buffers, 1)
    ]


def _word(values):
    return sum((value & 255) << (8 * place) for place, value in enumerate(values))


def _halves(low, high):
    bits = numpy.array([low, high], numpy.float16).view(numpy.uint16)
    return int(bits[0]) | int(bits[1]) << 16


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_threads_that_share_a_word_of_a_union_keep_every_write(tmp_path, target):
    x = INPUTS
    buffers = [("I", x), ("I", [0, 0]), ("I", [77, OLD] * 2), ("I", [0] * 8)]
    _, packed, pixels, group = _run(tmp_path, SHARED, target, buffers)
    assert packed == [_word(x[:4]), _word(x[4:])]
    expected = []
    for a, b, c, _ in (x[:4], x[4:]):
        expected += [77, _word([a, b + 1, c ^ 0x44, 255])]
    assert pixels == expected
    halves = [_halves(x[i] * 0.5, x[i + 1] * 0.5) for i in range(0, 8, 2)]
    low, high = (_word([2 * v for v in part]) for part in (x[:4], x[4:]))
    assert group == [*halves, low, low, high, high]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_several_components_of_a_byte_vector_in_a_union_are_written(tmp_path, target):
    x = INPUTS
    buffers = [("I", x), ("I", [OLD] * 4), ("I", [0] * 8)]
    _, packed, local = _run(tmp_path, COMPONENTS, target, buffers)
    assert packed == [_word([x[i], 7, x[i + 1] + 0x44, 9 + 0x44]) for i in (0, 2, 4, 6)]
    assert local == [0x04020303] * 4 + [0x04030201] * 4
