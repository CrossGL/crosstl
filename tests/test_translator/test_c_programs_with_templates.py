"""Templates with number parameters, structures behind buffer pointers and constant blocks of C kernels."""

import struct

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

BINS = """
template <int BINS> __device__ int bin_of(float v) { return min(BINS - 1, max(0, (int)floorf(v * BINS))); }
template <bool Up> __device__ float moved(float v) { return Up ? v + 1 : v - 1; }
__global__ void k(const float* in, float* o) {
  o[0] = bin_of<64>(in[0]) + bin_of<8>(in[1]); o[1] = moved<true>(in[0]) * moved<false>(in[1]);
}
"""
RULES = """
typedef struct __attribute__((packed)) { float radius; float align; uint n; } Rules;
kernel void k(global float2* out, constant Rules* rules, global const float2* in) {
  if (rules->n > 1) out[0] = rules->align * (in[0] - in[1]) + rules->radius * in[1];
}
"""
STRADDLING = """
struct Params { float dt; float damping; float3 gravity; int count; };
__global__ void k(float* o, Params p) {
  o[0] = p.dt; o[1] = p.damping; o[2] = p.gravity.x; o[3] = p.gravity.y; o[4] = p.gravity.z; o[5] = p.count;
}
"""


@pytest.mark.parametrize("suffix", (".cu", ".hip"))
@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_number_parameter_keeps_its_type(tmp_path, target, suffix):
    buffers = [("f", [0.5, 2.0]), ("f", [0.0, 0.0])]
    result = kernel_values(tmp_path, BINS, target, buffers, 1, suffix)
    assert result[-1] == [39.0, 1.5]


@pytest.mark.parametrize("target", ("cuda", "hip"))
def test_a_member_behind_a_buffer_pointer_scales_a_vector(tmp_path, target):
    path = tmp_path / "k.cl"
    path.write_text(RULES)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    # The vector types of these languages have no operators of their own.
    assert "rules->align *" not in code and "rules->radius *" not in code


@pytest.mark.parametrize(
    "target, suffix",
    # HLSL output binds the plain arguments of a HIP kernel after its buffers, whatever their order is.
    [
        (target, suffix)
        for target in VALUE_TARGETS
        for suffix in (".cu", ".hip")
        if (target, suffix) != ("directx", ".hip")
    ],
)
def test_a_vector_that_crosses_16_bytes_is_read_from_its_offset(
    tmp_path, target, suffix
):
    count = struct.unpack("f", struct.pack("i", 6))[0]
    buffers = [("f", [0.0] * 6), ("f", [1.0, 2.0, 3.0, 4.0, 5.0, count, 0.0, 0.0])]
    result = kernel_values(tmp_path, STRADDLING, target, buffers, 1, suffix)
    assert result[0] == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
