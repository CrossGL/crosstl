"""OpenCL C integer images, image sizes, image buffers and the atomic functions of OpenCL C 2.0."""

import re

import pytest

import crosstl
from crosstl.backend.OpenCL.images import OpenCLImageReadUnsupportedError
from tools.coverage import validators

VALIDATORS = {"directx": "hlsl", "opengl": "glsl", "vulkan": "spirv"}
SAMPLER = "constant sampler_t s = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP | CLK_FILTER_NEAREST;"
PROGRAMS = {
    "integer-reads": SAMPLER + """
kernel void k(global int4* o, read_only image2d_t i, read_only image2d_t u, write_only image2d_t w) {
    int2 p = (int2)(1, 2);
    int4 a = read_imagei(i, s, p);
    uint4 b = read_imageui(u, p);
    o[0] = a + convert_int4(b);
    write_imagei(w, p, a);
}""",
    "sizes": (
        """
kernel void k(global int* o, read_only image2d_t i, write_only image3d_t j, read_only image2d_array_t a) {
    o[0] = get_image_width(i) + get_image_height(i);
    int2 d = get_image_dim(i);
    int4 e = get_image_dim(j);
    o[1] = d.x * d.y + e.z + get_image_depth(j);
    o[2] = (int)get_image_array_size(a);
}"""
    ),
    "image-buffer": (
        "kernel void k(global float4* o, read_only image1d_buffer_t i) { o[0] = read_imagef(i, 3); }"
    ),
    "atomics": (
        """
kernel void k(global atomic_int* a, global int* o, local atomic_int* l) {
    atomic_init(l, 0);
    atomic_store_explicit(a, 5, memory_order_relaxed);
    o[0] = atomic_load_explicit(a, memory_order_relaxed, memory_scope_work_group);
    o[1] = atomic_load(a);
    int e = 3;
    o[2] = atomic_compare_exchange_strong(a, &e, 7);
    o[3] = e + atomic_exchange(a, 9) + atomic_fetch_add(a, 1);
}"""
    ),
    "flags": (
        """
kernel void k(global atomic_flag* f, global int* o) {
    o[0] = atomic_flag_test_and_set(f);
    atomic_flag_clear(f);
}"""
    ),
}
WITHOUT_WGSL = {"sizes", "image-buffer"}


@pytest.mark.parametrize(
    "target", ["directx", "opengl", "vulkan", "slang", "wgsl", "cuda", "hip", "rust"]
)
@pytest.mark.parametrize("program", list(PROGRAMS))
def test_output_compiles(tmp_path, target, program):
    if target == "wgsl" and program in WITHOUT_WGSL:
        pytest.skip("WGSL has no type for this image")
    path = tmp_path / "images.cl"
    path.write_text(PROGRAMS[program], encoding="utf-8")
    generated = crosstl.translate(str(path), backend=target, format_output=False)
    name = VALIDATORS.get(target, target)
    if validators.missing(name):
        pytest.skip(f"no {name} compiler")
    verdict = validators.validate(name, generated, "compute")
    assert verdict.accepted, verdict.log


@pytest.mark.parametrize(
    "operation", ("get_image_channel_order", "get_image_channel_data_type")
)
def test_image_format_queries_round_trip_only_to_opencl(tmp_path, operation):
    path = tmp_path / "format.cl"
    path.write_text(
        f"kernel void k(global int* o, read_only image2d_t i) {{ o[0] = {operation}(i); }}"
    )
    crossgl = tmp_path / "format.cgl"
    crossgl.write_text(crosstl.translate(str(path), backend="cgl", format_output=False))
    assert f"{operation}(i)" in crossgl.read_text()
    for source in (path, crossgl):
        generated = crosstl.translate(
            str(source), backend="opencl", format_output=False
        )
        assert f"{operation}(i)" in generated
    for target in ("directx", "opengl", "vulkan", "metal"):
        with pytest.raises(OpenCLImageReadUnsupportedError, match="host state"):
            crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize(
    "body",
    [
        "o[0] = read_imagei(i, (int2)(0)).x + (int)read_imagef(i, (int2)(0)).x;",
        "o[0] = atomic_load_explicit(a, memory_order_acquire, memory_scope_work_group);",
    ],
    ids=["mixed-elements", "acquire"],
)
def test_what_a_shader_cannot_express_is_refused(tmp_path, body):
    path = tmp_path / "refused.cl"
    path.write_text(
        "kernel void k(global int* o, read_only image2d_t i, global atomic_int* a) {"
        + body
        + "}",
        encoding="utf-8",
    )
    with pytest.raises(Exception) as refusal:
        crosstl.translate(str(path), backend="cgl", format_output=False)
    assert getattr(refusal.value, "project_diagnostic_code", None)


def test_an_image_before_a_buffer_has_its_own_binding(tmp_path):
    path = tmp_path / "order.cl"
    path.write_text(
        "kernel void k(read_only image2d_t i, global float4* o, read_only image2d_t j, global float* q) {"
        " o[0] = read_imagef(i, (int2)(0)) + read_imagef(j, (int2)(0)) * q[0]; }",
        encoding="utf-8",
    )
    code = crosstl.translate(str(path), backend="opengl", format_output=False)
    bindings = re.findall(r"binding = (\d+)", code)
    assert len(bindings) == 4
    assert len(set(bindings)) == 4
