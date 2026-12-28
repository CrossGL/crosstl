"""OpenCL C samplers with pixel coordinates in files whose kernels do not all read images."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

SAMPLER = """constant sampler_t still = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;
"""
ONE = "kernel void one(global int *q) { q[0] = 1; }\n"
READ = """kernel void read(read_only image2d_t image, global float4 *o) {
  o[0] = read_imagef(image, still, (int2)(get_global_id(0), 0));
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_sampler_that_nothing_reads(tmp_path, target):
    ((value,),) = kernel_values(
        tmp_path, SAMPLER + ONE, target, [("i", [0])], 1, suffix=".cl"
    )
    assert value == 1


@pytest.mark.parametrize("target", ("directx", "rust", "slang", "vulkan", "wgsl"))
def test_a_kernel_that_reads_images_beside_another(tmp_path, target):
    path = tmp_path / "kernels.cl"
    path.write_text(SAMPLER + READ + ONE)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "still" not in code
