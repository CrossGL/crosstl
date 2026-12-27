"""Locals that share a name with the workgroup memory of another kernel."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

KERNELS = """
__kernel void blur(__global const float *src, __global float4 *dst) {
  float4 acc = 0.0f;
  for (int k = 0; k <= 2; ++k) acc += src[k];
  dst[0] = acc;
}
__kernel void reduce(__global const float *x, __global float *s, __local float2 *acc) {
  const size_t l = get_local_id(0);
  acc[l] = (float2)(x[l]);
  barrier(CLK_LOCAL_MEM_FENCE);
  s[l] = acc[l].x;
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_local_is_not_the_memory_of_another_kernel(tmp_path, target):
    buffers = [("f", [1.0, 2.0, 4.0]), ("f", [0.0] * 4)]
    _, blurred = kernel_values(
        tmp_path, KERNELS, target, buffers, 1, suffix=".cl", entry_point="blur"
    )
    assert blurred == [7.0] * 4


@pytest.mark.parametrize("target", ("directx", "rust"))
def test_both_kernels_of_one_file(tmp_path, target):
    path = tmp_path / "kernels.cl"
    path.write_text(KERNELS)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "0 +=" not in code
    assert "acc_" in code
