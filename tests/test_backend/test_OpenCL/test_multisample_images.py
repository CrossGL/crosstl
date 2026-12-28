"""OpenCL C's read-only images with several samples in each texel, and casts to the pointer-sized integers."""

import pytest

import crosstl
from crosstl.backend.OpenCL.images import OpenCLImageReadUnsupportedError
from tests.kernel_value_helpers import kernel_values


def _translate(tmp_path, source, target):
    path = tmp_path / "kernel.cl"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


KERNEL = """__kernel void k(__global float4* o, __global int* n, read_only image2d_msaa_t a,
    read_only image2d_array_msaa_t b, read_only image2d_msaa_depth_t d, read_only image2d_msaa_t u) {
    int i = get_global_id(0);
    o[0] = read_imagef(a, (int2)(i, 1), 2) + read_imagef(b, (int4)(i, 1, 0, 0), 1);
    o[1].x = read_imagef(d, (int2)(1), 0);
    n[0] = get_image_num_samples(a) + (int)get_image_array_size(b) + get_image_width(a);
    n[1] = read_imagei(u, (int2)(i, 1), 0).x; }"""


@pytest.mark.parametrize("target", ["directx", "vulkan", "slang", "rust", "opencl"])
def test_multisample_images_reach_every_target_with_them(tmp_path, target):
    assert _translate(tmp_path, KERNEL, target)


def test_reads_and_queries_name_the_sample(tmp_path):
    code = _translate(tmp_path, KERNEL, "opengl")
    assert "uniform sampler2DMS a;" in code
    assert "uniform sampler2DMSArray b;" in code
    assert "uniform isampler2DMS u;" in code
    assert "texelFetch(a, ivec2(i, 1), 2)" in code
    assert "texelFetch(b, ivec4(i, 1, 0, 0).xyz, 1)" in code
    assert "o[1].x = texelFetch(d, ivec2(1), 0).x;" in code
    assert "textureSamples(a)" in code
    assert "textureSize(b).z" in code and "textureSize(a).x" in code


def test_a_read_without_a_sample_number_is_refused(tmp_path):
    source = "__kernel void k(__global float4* o, read_only image2d_msaa_t a) { o[0] = read_imagef(a, (int2)(0)); }"
    with pytest.raises(OpenCLImageReadUnsupportedError, match="a sample"):
        _translate(tmp_path, source, "opengl")


def test_casts_to_size_t_keep_all_bits(tmp_path):
    source = """__kernel void k(__global uint* o, __global const double* d) {
        ulong u = as_size_t(d[0]); long s = as_ptrdiff_t(u);
        o[0] = (uint)(u >> 32); o[1] = (uint)u; o[2] = (uint)(as_uintptr_t(s) >> 32); }"""
    buffers = [("I", [0] * 3), ("d", [-1.1])]
    out, _doubles = kernel_values(tmp_path, source, "vulkan", buffers, 1, ".cl")
    assert out == [0xBFF19999, 0x9999999A, 0xBFF19999]
