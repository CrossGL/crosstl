"""Storage images with a texel format as kernel arguments in OpenCL C output."""

from __future__ import annotations

import pytest

import crosstl
from tools.coverage import validators

SURFACE = """
__global__ void water(cudaSurfaceObject_t shown, cudaTextureObject_t from, float t) {
  int x = threadIdx.x, y = threadIdx.y;
  uchar4 c = tex2D<uchar4>(from, x, y);
  float4 d = make_float4(c.x, c.y, c.z, c.w) * t;
  surf2Dwrite(make_uchar4(d.x, d.y, d.z, 255), shown, x * sizeof(uchar4), y);
}
"""


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_a_surface_is_an_image_that_the_kernel_writes(tmp_path, suffix):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(SURFACE if suffix == ".cu" else SURFACE.replace("cuda", "hip"))
    code = crosstl.translate(str(path), backend="opencl", format_output=False)
    assert "__write_only image2d_t shown" in code
    assert "write_imageui(shown, " in code
    if validators.available("opencl"):
        result = validators.validate("opencl", code)
        assert getattr(result, "ok", result), result
