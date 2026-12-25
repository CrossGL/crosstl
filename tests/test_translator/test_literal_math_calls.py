"""Calls of mathematical functions on literals and constants, beside values of a known type."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
from tools.coverage import validators

SOURCE = """
constant float H = 0.5f;
kernel void k(global float* o) {
  o[0] = pow(2.0f, 3.0f) * o[7] + powr(H, 2.0f) / (4.0f * powr(H, 3.f));
  o[1] = sqrt(4.0f) * o[7];
  o[2] = fabs(-2.0f) * o[7] + floor(H) * o[7] + fmod(5.0f, 3.0f) * o[7];
  o[3] = fma(5.0f, 2.0f, 1.0f) * o[7] + step(5.0f, 2.0f) * o[7];
  o[4] = hypot(3.0f, 4.0f) * o[7] + rsqrt(4.0f) * o[7];
  o[5] = clamp(2.0f, 0.5f, 1.0f) * o[7] + fmin(2.0f, 0.5f) * o[7];
  o[6] = mix(2.0f, 4.0f, 0.5f) * o[7];
}
"""


@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl", "wgsl", "slang"])
def test_values(tmp_path, target):
    buffers = [("f", [0.0] * 7 + [2.0])]
    # OpenCL C input numbers the buffers of a kernel after the constants of the program.
    source = SOURCE.replace("constant float H = 0.5f;", "#define H 0.5f")
    if target == "wgsl":  # Naga refuses a mix of literals alone, which WGSL allows.
        source = source.replace("mix(2.0f", "mix(2.0f * o[7] / 2.0f")
    (values,) = kernel_values(tmp_path, source, target, buffers, 1, suffix=".cl")
    assert values[:7] == pytest.approx([16.5, 4, 8, 22, 11, 3, 6], abs=1e-5)


@pytest.mark.parametrize("target", ["mojo", "opencl", "cuda", "hip"])
def test_compiles(tmp_path, target):
    path = tmp_path / "kernel.cl"
    path.write_text(SOURCE)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    if target == "mojo":
        assert "comptime H: Float32 = 0.5" in code
        assert "sqrt(Float32(4.0))" in code
    if validators.available(target):
        result = validators.validate(target, code)
        assert result.accepted, result.log
