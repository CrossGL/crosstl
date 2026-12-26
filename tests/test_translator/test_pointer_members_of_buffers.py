"""Members of a structure in a buffer that a local pointer or a function's pointer parameter names."""

import pytest

from tests.kernel_value_helpers import kernel_values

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
