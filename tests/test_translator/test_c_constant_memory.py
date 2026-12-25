"""Constant memory, templates over templates and single-precision functions of CUDA and HIP; wide vectors of OpenCL C."""

import struct

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

CONSTANT_MEMORY = """
enum class Filter : int { Box = 0, Tent = 7 };
struct Settings { float m[3][4]; float2 size; Filter filter; unsigned flags; };
__constant__ Settings settings;
__constant__ float weights[5];
__constant__ int one;
__constant__ float3 directions[2];
__global__ void k(float* o) {
  o[0] = settings.m[1][2]; o[1] = weights[4]; o[2] = one; o[3] = settings.flags;
  o[4] = directions[1].y; o[5] = settings.filter == Filter::Tent; o[6] = settings.size.y;
}
"""
VECTOR_MEMBERS = """
struct SimParams { float3 gravity; float dt; float3 lowest; float cell; uint3 grid; unsigned count; float radius; };
__constant__ SimParams params;
__global__ void k(float* o) {
  o[0] = params.gravity.x; o[1] = params.dt; o[2] = params.lowest.z; o[3] = params.cell;
  o[4] = params.grid.y; o[5] = params.count; o[6] = params.radius;
}
"""
TEMPLATES = """
#include <limits>
namespace ops {
template <typename T> struct Plus {
  static constexpr T identity() { return T(0); }
  __device__ T operator()(T a, T b) const { return a + b; }
};
template <typename T> struct Most {
  static constexpr T identity() { return std::numeric_limits<T>::lowest(); }
  __device__ T operator()(T a, T b) const { return a > b ? a : b; }
};
}
template <typename T, template <typename> class Op, int kCount = 4>
__global__ void fold(const T* in, T* out) {
  T held[kCount]; T total = Op<T>::identity(); Op<T> op;
  for (int i = 0; i < kCount; ++i) { held[i] = in[i]; total = op(total, held[i]); }
  out[0] = total;
}
template __global__ void fold<float, ops::%s>(const float*, float*);
"""
SINGLE = """
__global__ void k(const int* p, float* o) {
  int i = p[0];
  o[0] = hypotf(i, 4); o[1] = powf(i, 2); o[2] = fmodf(i, 2); o[3] = sqrtf(i + 1); o[4] = copysignf(i, -1);
  o[5] = ldexpf(i, 2);
}
"""
WIDE = """
kernel void k(global const float* restrict in, global float* restrict out, const int n) {
  float8 v = vload8(0, in);
  float sum = 0;
  for (int d = 0; d < n; ++d) sum += v[d] * (d + 1);
  out[0] = sum;
}
"""


@pytest.mark.parametrize("suffix", (".cu", ".hip"))
@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_constant_memory_has_the_offsets_that_the_host_writes(tmp_path, target, suffix):
    # The bits of the integers 7 and 9 as floats.
    settings = [float(i) for i in range(14)] + [9.809089e-45, 1.261169e-44]
    buffers = [
        ("f", settings),
        ("f", [1.0, 2.0, 3.0, 4.0, 5.0]),
        ("i", [11]),
        ("f", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        ("f", [0.0] * 7),
    ]
    result = kernel_values(tmp_path, CONSTANT_MEMORY, target, buffers, 1, suffix)
    assert result[-1] == [6.0, 5.0, 11.0, 9.0, 5.0, 1.0, 13.0]


@pytest.mark.parametrize("suffix", (".cu", ".hip"))
@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_vectors_of_three_beside_a_scalar_keep_their_offsets(tmp_path, target, suffix):
    members = [1.0, 2.0, 3.0, 0.5, 4.0, 5.0, 6.0, 7.0, 8, 9, 10, 11, 12.0]
    words = [
        struct.unpack(
            "<I", struct.pack("<f" if isinstance(value, float) else "<I", value)
        )[0]
        for value in members
    ]
    buffers = [("I", words + [0] * 3), ("f", [0.0] * 7)]
    result = kernel_values(tmp_path, VECTOR_MEMBERS, target, buffers, 1, suffix)
    assert result[-1] == [1.0, 0.5, 6.0, 7.0, 9.0, 11.0, 12.0]


@pytest.mark.parametrize("suffix", (".cu", ".hip"))
@pytest.mark.parametrize("target", ("metal", "opencl", "cuda", "hip", "mojo"))
def test_constant_memory_with_an_enumeration_translates(tmp_path, target, suffix):
    path = tmp_path / f"k{suffix}"
    path.write_text(CONSTANT_MEMORY)
    assert crosstl.translate(str(path), backend=target)


@pytest.mark.parametrize("suffix", (".cu", ".hip"))
@pytest.mark.parametrize("operation, expected", (("Plus", -10.0), ("Most", -1.0)))
def test_a_template_takes_a_template(tmp_path, suffix, operation, expected):
    buffers = [("f", [-1.0, -2.0, -3.0, -4.0]), ("f", [0.0])]
    source = TEMPLATES % operation
    result = kernel_values(tmp_path, source, "vulkan", buffers, 1, suffix)
    assert result[-1] == [expected]


@pytest.mark.parametrize("suffix", (".cu", ".hip"))
@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_integers_become_floats_for_single_precision_functions(
    tmp_path, target, suffix
):
    buffers = [("i", [3]), ("f", [0.0] * 6)]
    result = kernel_values(tmp_path, SINGLE, target, buffers, 1, suffix)
    assert result[-1] == pytest.approx([5.0, 9.0, 1.0, 2.0, -3.0, 12.0], rel=1e-5)


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_component_of_a_wide_vector_is_read_by_its_index(tmp_path, target):
    values = [1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 0.0, 4.0]
    buffers = [("f", values), ("f", [0.0]), ("i", [8])]
    result = kernel_values(tmp_path, WIDE, target, buffers, 1, ".cl")
    assert result[1] == [54.0]


def test_a_write_by_index_to_a_wide_vector_is_refused(tmp_path):
    path = tmp_path / "k.cl"
    path.write_text(WIDE.replace("sum += v[d] * (d + 1);", "v[d] = 0;"))
    with pytest.raises(Exception, match="component by its index"):
        crosstl.translate(str(path), backend="metal")
