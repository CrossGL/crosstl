"""Members of a structure in a buffer that a local pointer or a function's pointer parameter names."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values, run_code

PLAIN = """
typedef struct { float4 pos; float rho; float rest[3]; } P;
kernel void k(global P* ps) {
  global P* s = &ps[1];
  float3 q = s->pos.xyz;
  s->rho = dot(s->pos.xyz - ps[0].pos.xyz, s->pos.xyz - ps[0].pos.xyz);
  s->rest[1] = q.y + s->pos.w;
}
"""
PACKED = """
struct P { float4 pos; float3 n; float rho; };
__device__ float sq(const P* p) { return p->pos.w * p->n.y + p->rho; }
__global__ void k(P* ps, float* o) {
  P* s = &ps[1];
  s->n.y = 5;
  s->pos.w += s->pos.x;
  o[0] = sq(s) + dot(s->pos, s->pos);
  P l = *s;
  P* m = &l;
  m->pos.w = 2;
  o[1] = sq(m);
}
"""
VALUED = ["vulkan", "directx", "opengl", "wgsl", "slang"]


@pytest.mark.parametrize("target", VALUED)
def test_swizzles_through_a_pointer(tmp_path, target):
    first, second = [1.0, 1, 1, 1, 0, 0, 0, 0], [2.0, 3, 4, 5, 0, 0, 0, 0]
    (values,) = kernel_values(
        tmp_path, PLAIN, target, [("f", first + second)], 1, suffix=".cl"
    )
    assert values == first + [2.0, 3, 4, 5, 14, 0, 8, 0]


@pytest.mark.parametrize("target", VALUED)
@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_a_function_reads_packed_members(tmp_path, suffix, target):
    element = [1.0, 2, 3, 4, 6, 7, 8, 9]
    buffers = [("f", [0.0] * 8 + element), ("f", [0.0, 0.0])]
    values = kernel_values(tmp_path, PACKED, target, buffers, 1, suffix=suffix)
    # pos.w becomes 5, so the first is 5 * 5 + 9 and the square of (1, 2, 3, 5), the second 2 * 5 + 9.
    assert values[1] == [34 + 39, 19]


LOCAL_BESIDE_A_BUFFER = """
#include <metal_stdlib>
using namespace metal;
struct Pair { float low, high; };
kernel void sum(device const float* source [[buffer(0)]], device float* out [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {
    float a[2][2];
    device const Pair* pairs = (device const Pair*)(source + 4 * i);
    for (int r = 0; r < 2; r++) { a[r][0] = pairs[r].low; a[r][1] = pairs[r].high; }
    a[0][1] += a[1][0];
    out[i] = a[0][1] * 10 + a[1][1];
}
kernel void other(device const float* a [[buffer(0)]], device float* out [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
    device const Pair* p = (device const Pair*)a + i;
    out[i] = p->low * p[1].high;
}
"""


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl"])
def test_a_local_array_is_no_buffer_of_another_kernel(tmp_path, target):
    """A write to ``a`` was refused, since the other kernel only reads its buffer ``a``."""
    path = tmp_path / "kernels.metal"
    path.write_text(LOCAL_BESIDE_A_BUFFER)
    artifacts = crosstl.translate_artifacts(str(path), target, format_output=False)
    code = next(item.code for item in artifacts if "source" in item.code)
    buffers = [("f", [float(n * n) for n in range(8)]), ("f", [0.0] * 2)]
    values = run_code(tmp_path, VALUE_TARGETS[target], code, buffers, 2)
    assert values[1] == [59.0, 659.0]
