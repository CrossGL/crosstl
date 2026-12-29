"""Compare typed OpenCL C image probes with the native overload and known pixels."""

import os

import pytest

from tools.coverage import probes, runner, validators
from tools.coverage.features import opencl

HEADER = """
// OpenCL v2.0 s6.13.14 - Image read and write functions
int __ovld get_image_channel_order(read_only image2d_t);
int __ovld get_image_channel_data_type(read_only image2d_t);
int __ovld get_image_num_mip_levels(read_only image2d_t);
int __ovld get_image_num_samples(read_only image2d_msaa_t);
size_t __ovld get_image_array_size(read_only image1d_array_t);
int __ovld get_image_depth(read_only image3d_t);
int2 __ovld get_image_dim(read_only image2d_t);
float4 __ovld read_imagef(read_only image2d_t, sampler_t, float2);
int4 __ovld read_imagei(read_only image2d_t, sampler_t, float2);
uint4 __ovld read_imageui(read_only image2d_t, sampler_t, float2);
void __ovld write_imagef(write_only image2d_t, int2, float4);
void __ovld write_imagei(write_only image2d_t, int2, int4);
void __ovld write_imageui(write_only image2d_t, int2, uint4);
"""
CATALOG = {f.name: opencl.counterpart(f, set()) for f in opencl.parse(HEADER)}


@pytest.mark.parametrize(
    "name,texture,operation",
    [
        ("get_image_channel_order", "texture2D", "get_image_channel_order(u0)"),
        ("get_image_channel_data_type", "texture2D", "get_image_channel_data_type(u0)"),
        ("get_image_num_mip_levels", "texture2D", "textureQueryLevels(u0)"),
        ("get_image_num_samples", "texture2DMS", "textureSamples(u0)"),
        ("get_image_array_size", "texture1DArray", "textureSize(u0, 0).y"),
        ("get_image_depth", "texture3D", "textureSize(u0, 0).z"),
        ("read_imagei", "itexture2D", "textureLod(u0, a1, a2, 0.0)"),
        ("write_imageui", "uimage2D", "imageStore(u0, a1, a2)"),
    ],
)
def test_opencl_image_probe_preserves_shape_and_component_type(
    name, texture, operation
):
    source = probes.build(CATALOG[name], "crossgl").source
    assert f"uniform {texture} u0;" in source
    assert operation in source
    if name.startswith("read_image"):
        assert (
            "sampler(coord::pixel, address::clamp_to_edge, filter::nearest)" in source
        )
    else:
        assert "sampler" not in source


@pytest.mark.skipif(not validators.available("opencl"), reason="clang is missing")
def test_opencl_native_and_crossgl_image_probes_compile():
    results = runner.run(
        [(f, d, "opencl") for f in CATALOG.values() for d in ("input", "output")], 1
    )
    assert all(r.outcome == "supported" and r.validator == "clang" for r in results), [
        (r.feature.name, r.detail) for r in results if r.outcome != "supported"
    ]


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"),
    reason="requires PyOpenCL and a device with image support",
)
def test_typed_image_probes_match_native_and_host_pixels():
    import numpy as np

    cl = pytest.importorskip("pyopencl")
    devices = [
        d
        for p in cl.get_platforms()
        for d in p.get_devices()
        if d.available and d.compiler_available and d.image_support
    ]
    if not devices:
        pytest.skip("no OpenCL device with image support")
    context = cl.Context([devices[0]])
    flags = cl.mem_flags

    def check(name, inputs, pixels, output, expected_image):
        native = probes.build(CATALOG[name], "opencl")
        source = probes.build(CATALOG[name], "crossgl")
        generated = runner.translate(source.source, source.suffix, "opencl", "cgl")
        shape = pixels.shape[1], pixels.shape[0]
        for code, entry in ((native.source, native.entry), (generated, "compute_main")):
            program = cl.Program(context, code).build(options=["-cl-std=CL3.0"])
            result = np.full_like(output, 12345)
            buffers = [
                cl.Buffer(context, flags.READ_WRITE | flags.COPY_HOST_PTR, hostbuf=x)
                for x in [*inputs, result]
            ]
            image = cl.create_image(
                context,
                flags.READ_WRITE | flags.COPY_HOST_PTR,
                fmt,
                shape=shape,
                hostbuf=pixels,
            )
            cl.Kernel(program, entry)(queue, (len(output),), (1,), *buffers, image)
            cl.enqueue_copy(queue, result, buffers[-1]).wait()
            stored = np.empty_like(pixels)
            cl.enqueue_copy(
                queue, stored, image, origin=(0, 0, 0), region=(*shape, 1)
            ).wait()
            np.testing.assert_array_equal(result, output, err_msg=name)
            np.testing.assert_array_equal(stored, expected_image, err_msg=name)

    with cl.CommandQueue(context) as queue:
        for suffix, dtype, channel, offset in (
            ("f", np.float32, cl.channel_type.FLOAT, 0.25),
            ("i", np.int32, cl.channel_type.SIGNED_INT32, -200),
            ("ui", np.uint32, cl.channel_type.UNSIGNED_INT32, 1 << 31),
        ):
            fmt = cl.ImageFormat(cl.channel_order.RGBA, channel)
            pixels = np.arange(3 * 5 * 4, dtype=dtype).reshape((3, 5, 4))
            pixels += dtype(offset)
            if suffix == "f":
                check("get_image_dim", [], pixels, np.array([[5, 3]], np.int32), pixels)
            # Coordinates are successive overlapping pairs. Exercise clamping on both sides.
            coords = np.array([-1.5, 1.25, 2.75, 6.25, 0.5], np.float32)
            expected = pixels[[1, 2, 2, 0], [0, 1, 2, 4]]
            check("read_image" + suffix, [coords], pixels, expected, pixels)
            xy = np.array([0, 1, 2, 0], np.int32)
            values = np.arange(101, 107, dtype=dtype) + dtype(offset)
            if suffix == "i":
                # The int probe reads both arguments through the same input buffer.
                data = np.concatenate((xy, values))
                inputs, values = [data], data[2:]
            else:
                inputs = [values, xy] if suffix == "f" else [xy, values]
            expected = pixels.copy()
            for i, (x, y) in enumerate(zip(xy, xy[1:])):
                expected[y, x] = values[i : i + 4]
            check(
                "write_image" + suffix, inputs, pixels, np.zeros(3, np.uint32), expected
            )


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"),
    reason="requires PyOpenCL and a device with image support",
)
def test_image_format_is_supplied_by_the_host():
    import numpy as np

    cl = pytest.importorskip("pyopencl")
    devices = [
        d
        for p in cl.get_platforms()
        for d in p.get_devices()
        if d.available and d.compiler_available and d.image_support
    ]
    if not devices:
        pytest.skip("no OpenCL device with image support")
    context = cl.Context([devices[0]])
    flags = cl.mem_flags
    formats = [
        (cl.channel_order.R, cl.channel_type.FLOAT),
        (cl.channel_order.RGBA, cl.channel_type.SIGNED_INT32),
        (cl.channel_order.RGBA, cl.channel_type.UNORM_INT8),
    ]
    images = [
        cl.create_image(context, flags.READ_ONLY, cl.ImageFormat(*fmt), shape=(3, 2))
        for fmt in formats
    ]
    with cl.CommandQueue(context) as queue:
        for field, operation in enumerate(
            ("get_image_channel_order", "get_image_channel_data_type")
        ):
            native = probes.build(CATALOG[operation], "opencl")
            direct = probes.build(CATALOG[operation], "crossgl")
            exported = runner.translate(native.source, native.suffix, "cgl", "opencl")
            for code in (
                native.source,
                runner.translate(native.source, native.suffix, "opencl", "opencl"),
                runner.translate(exported, ".cgl", "opencl", "cgl"),
                runner.translate(direct.source, direct.suffix, "opencl", "cgl"),
            ):
                program = cl.Program(context, code).build(options=["-cl-std=CL3.0"])
                (kernel,) = program.all_kernels()
                # Reuse the kernel with several image formats, changing only its argument.
                for image, fmt in zip(images, formats):
                    result = np.array([-1, -2], np.int32)
                    outp = cl.Buffer(
                        context, flags.READ_WRITE | flags.COPY_HOST_PTR, hostbuf=result
                    )
                    kernel(queue, (1,), (1,), outp, image)
                    cl.enqueue_copy(queue, result, outp).wait()
                    np.testing.assert_array_equal(
                        result, [fmt[field], -2], err_msg=code
                    )


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"),
    reason="requires PyOpenCL and PoCL with image support",
)
@pytest.mark.parametrize(
    "name, order, channel",
    [
        ("storage-image", "RGBA", "FLOAT"),
        ("unorm-storage-image", "RGBA", "UNORM_INT8"),
        ("integer-storage-image", "R", "UNSIGNED_INT32"),
    ],
)
def test_storage_probe_writes_just_the_requested_texel(name, order, channel):
    import numpy as np

    from tools.coverage import opencl_compute, storage_writes

    from .construct_grammar import construct_feature

    cl = pytest.importorskip("pyopencl")
    queue = opencl_compute._device()
    if queue is None or not queue.device.image_support:
        pytest.skip("no PoCL CPU device with image support")
    feature = construct_feature("opencl", name)
    native = probes.build(feature, "opencl")
    crossgl = runner.translate(
        native.source, native.suffix, "cgl", "opencl", **runner.probe_options(feature)
    )
    template = probes.build(feature, "crossgl")
    value, (_, _, _, texel) = storage_writes.expected(feature)
    fmt = cl.ImageFormat(
        getattr(cl.channel_order, order), getattr(cl.channel_type, channel)
    )
    flags = cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR
    context = queue.context
    with queue:
        for code in (
            native.source,
            runner.translate(crossgl, ".cgl", "opencl", "cgl"),
            runner.translate(template.source, template.suffix, "opencl", "cgl"),
        ):
            (kernel,) = (
                cl.Program(context, code).build(options=["-cl-std=CL3.0"]).all_kernels()
            )
            inputs = np.array([value, 17.5], np.float32)
            result = np.full(2, 0xFF004342, np.uint32)
            pixels = np.full(16 * len(texel), 0x35, np.uint8)
            expected = texel + pixels[len(texel) :].tobytes()
            source = cl.Buffer(context, flags, hostbuf=inputs)
            output = cl.Buffer(context, flags, hostbuf=result)
            image = cl.create_image(context, flags, fmt, shape=(4, 4), hostbuf=pixels)
            kernel(queue, (1,), (1,), source, output, image)
            read_back = np.empty_like(inputs)
            cl.enqueue_copy(queue, read_back, source).wait()
            cl.enqueue_copy(queue, result, output).wait()
            cl.enqueue_copy(
                queue, pixels, image, origin=(0, 0, 0), region=(4, 4, 1)
            ).wait()
            assert pixels.tobytes() == expected, code
            assert result.tolist() == [0, 0xFF004342], code
            assert read_back.tobytes() == inputs.tobytes(), code
