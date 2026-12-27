"""CUDA templates whose types come from a structure's specialization, and programs that declare ``uint``."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

BODIES = """
template <typename T> struct vec4 { typedef float4 Type; };
template <> struct vec4<int> { typedef int4 Type; };
template <typename T>
__device__ T weight(typename vec4<T>::Type p, T scale) { return p.w * scale; }
template <typename T>
__global__ void integrate(typename vec4<T>::Type* positions, T scale) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  positions[i].x += weight<T>(positions[i], scale);
}
void run(float4* p, int4* q) {
  integrate<float><<<1, 1>>>(p, 2.0f);
  integrate<int><<<1, 1>>>(q, 3);
}
"""
OWN_UINT = """
typedef unsigned int uint;
__device__ uint next(uint a, uint step) { return a + step; }
__global__ void k(uint* o, uint n) {
  uint i = blockIdx.x;
  o[i] = next(i, n) - 5u;
}
"""


@pytest.mark.parametrize("target", [*VALUE_TARGETS, "metal", "opencl", "mojo", "hip"])
def test_a_specialization_gives_the_types_of_a_template(tmp_path, target):
    path = tmp_path / "bodies.cu"
    path.write_text(BODIES)
    for kernel in ("integrate_float", "integrate_int"):
        code = crosstl.translate(
            str(path), backend=target, format_output=False, entry_point=kernel
        )
        assert "vec4<" not in code.replace("vec4<f32>", "").replace("vec4<i32>", "")


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_a_program_declares_uint_itself(tmp_path, suffix, target):
    arguments = ("I", [7, 0, 0, 0])
    values, _arguments = kernel_values(
        tmp_path, OWN_UINT, target, [("I", [9] * 4), arguments], 4, suffix=suffix
    )
    assert values == [2, 3, 4, 5]
