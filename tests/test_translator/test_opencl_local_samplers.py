"""Samplers that a function fixes, in OpenCL C output."""

import crosstl
from tools.coverage import validators


def test_a_function_declares_the_sampler_it_fixes(tmp_path):
    path = tmp_path / "read.cl"
    path.write_text("""
kernel void read(read_only image2d_t img, global float* o) {
  const sampler_t s = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;
  o[0] = read_imagef(img, s, (int2)(get_global_id(0), 1)).x;
}
""")
    code = crosstl.translate(str(path), backend="opencl", format_output=False)
    assert (
        "const sampler_t s = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE"
        " | CLK_FILTER_NEAREST;" in code
    )
    if validators.available("opencl"):
        verdict = validators.validate("opencl", code, "compute")
        assert verdict.accepted, verdict.log
