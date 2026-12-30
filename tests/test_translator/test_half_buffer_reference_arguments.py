"""Functions that write an element of a buffer of halves through a reference.

HLSL output keeps such a buffer as ``uint16_t``, so its element ``asfloat16(o[i])`` is no lvalue.
"""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

SOURCE = """
#include <cuda_fp16.h>
struct S { half a; half b; float c; };
inline __device__ void add(half& dst, float src) { dst = __float2half(__half2float(dst) + src); }
inline __device__ void add(int& dst, float src) { dst += (int)src; }
inline __device__ void fill(S& dst, float src) { dst.a = __float2half(src); dst.c = src; }
inline __device__ float take(half& dst, float src) { add(dst, src); return src * 2.0f; }
extern "C" __global__ void k(const float* a, half* o, int* p, S* s, half2* h, unsigned int n) {
  unsigned int i = threadIdx.x;
  add(o[(size_t)i * n + 1], a[0]);
  add(p[(size_t)i * n], a[1]);
  add(s[i].b, a[2]);
  fill(s[i + 1], a[3]);
  add(h[i].y, a[4]);
  p[1] = (int)take(o[i + 2], a[5]);
  if (take(o[i + 3], a[6]) > 10.0f) { p[2] = 5; }
  a[7] > 7.0f ? add(o[i + 4], 1.0f) : add(o[i + 5], 2.0f);
}
"""
VALUES = [float(k + 1) for k in range(8)]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_elements_members_and_components_are_written(tmp_path, target):
    buffers = [
        ("f", VALUES),
        ("e", [1.0] * 6),
        ("i", [10, 0, 0]),
        # Two halves and a float, which takes the place of two halves.
        ("e", [1.0, 2.0, 0.0, 0.0] * 2),
        ("e", [1.0, 2.0]),
        ("I", [1]),
    ]
    options = {} if target == "rust" else {"narrow_buffer_layout": "source"}
    values = kernel_values(
        tmp_path,
        SOURCE,
        target,
        buffers,
        1,
        suffix=".cu",
        source_options={"threadgroup_size": [1, 1, 1]},
        **options,
    )
    assert values[1] == [1.0, 2.0, 7.0, 8.0, 2.0, 1.0]
    assert values[2] == [12, 12, 5]
    # The float 4.0 has the bits of the halves 0.0 and 2.25.
    assert values[3] == [1.0, 5.0, 0.0, 0.0, 4.0, 2.0, 0.0, 2.25]
    assert values[4] == [1.0, 7.0]
