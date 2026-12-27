"""Components that CUDA and HIP programs select behind the address of another one."""

import pytest

import crosstl
from crosstl.translator.codegen.pointer_reinterpret import (
    PointerReinterpretationError,
)
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

KERNEL = """
struct Box {
  float3 lo, hi;
  __device__ bool hit(const float3& o, const float3& inverse, float* near) const {
    float first = 0.0f, last = 100.0f;
    for (int a = 0; a < 3; ++a) {
      const float n = ((&lo.x)[a] - (&o.x)[a]) * (&inverse.x)[a];
      const float f = ((&hi.x)[a] - (&o.x)[a]) * (&inverse.x)[a];
      first = fmaxf(first, fminf(n, f)); last = fminf(last, fmaxf(n, f));
    }
    *near = first;
    return first <= last;
  }
};
__global__ void trace(float* o, const Box* boxes) {
  float3 from = make_float3(0.5f, 0.5f, -1.0f), inverse = make_float3(1e6f, 1e6f, 0.5f);
  float near = -1.0f;
  o[0] = boxes[0].hit(from, inverse, &near);
  o[1] = near;
  int i = blockIdx.x + 1;
  (&from.x)[i] = 9.0f;
  *(&from.x + 2) = 8.0f;
  o[2] = from.y + from.z + *(&from.y + 1) + (&from.y)[i];
}
"""


@pytest.mark.parametrize("suffix", (".cu", ".hip"))
@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_components_behind_an_address(tmp_path, target, suffix):
    boxes = [0.0, 0.0, 3.0, 1.0, 1.0, 4.0]
    buffers = [("f", [0.0] * 3), ("f", boxes)]
    values, _ = kernel_values(
        tmp_path, KERNEL, target, buffers, 1, suffix=suffix, dx_layout=True
    )
    assert values == [1.0, 2.0, 33.0]


@pytest.mark.parametrize("target", ("metal", "opencl", "mojo"))
def test_no_address_of_a_component_is_left(tmp_path, target):
    path = tmp_path / "kernel.cu"
    path.write_text(KERNEL)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "&from" not in code and "&lo" not in code


KEPT = """
__device__ void swap(float* a, float* b) { float t = *a; *a = *b; *b = t; }
__global__ void k(float* o, float4* s) {
  float3 v = make_float3(1, 2, 3);
  const float* p = &v.y;
  o[0] = p[1];
  swap(&v.x, &v.z);
  swap(&s[0].x, &s[0].w);
}
"""


@pytest.mark.parametrize(
    "target, second, last",
    (
        ("opencl", "(float*)((&v))) + 2", "(__global float*)((&s[0]))) + 3"),
        ("mojo", ".bitcast[Float32]() + 2", ".bitcast[Float32]() + 3"),
    ),
)
def test_a_kept_address_is_one_into_the_vector(tmp_path, target, second, last):
    path = tmp_path / "kernel.cu"
    path.write_text(KEPT)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert second in code
    assert last in code


def test_components_of_three_in_a_buffer_are_not_read_as_an_array(tmp_path):
    """The next vector of the buffer lies elsewhere in OpenCL C than in CUDA."""
    path = tmp_path / "kernel.cu"
    path.write_text(
        "__device__ float sum(const float* p, int n) { float t = 0; for (int i = 0; i < n; ++i) t += p[i]; return t; }"
        "struct Pair { float3 a, b; };"
        "__global__ void k(float* o, int n) { Pair v[2]; v[0].a.x = o[1]; o[0] = sum(&v[0].a.x, n); }"
    )
    with pytest.raises(PointerReinterpretationError):
        crosstl.translate(str(path), backend="opencl")
