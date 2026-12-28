"""Compare actual OpenCL C image reads on PoCL with the translated shaders on lavapipe.

The matrix normally runs the target's own probe as a stand-in. Here the original
kernel and the Vulkan host receive the same texture, sampler and coordinates.
"""

import os

import numpy as np
import pytest

from tests.coverage.construct_grammar import construct_feature
from tools.coverage import execution, opencl_compute, probes, runner, spirv_input

from . import glsl_resources

_SHAPES = {
    "sampled-texture": "2D",
    "texture-1d": "1D",
    "texture-1d-array": "1DArray",
    "texture-2d-array": "2DArray",
    "texture-3d": "3D",
    "texture-argument": "2D",
    "texture-in-helper": "2D",
}


@pytest.fixture(scope="module")
def device():
    cl = pytest.importorskip("pyopencl")
    queue = opencl_compute._device()
    if queue is None or not queue.device.image_support:
        pytest.skip("requires a PoCL CPU device with image support")
    return cl, queue


def _image(cl, queue, shape, pixels):
    flags = cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR
    fmt = cl.ImageFormat(cl.channel_order.RGBA, cl.channel_type.FLOAT)
    size = glsl_resources.extents(shape, 0)
    if shape == "1DArray":
        # PyOpenCL's (width, layers) shortcut can allocate a single layer.
        desc = cl.ImageDescriptor()
        desc.image_type = cl.mem_object_type.IMAGE1D_ARRAY
        desc.shape = size
        desc.array_size = size[-1]
        image = cl.Image(queue.context, flags, fmt, desc=desc, hostbuf=pixels)
    else:
        image = cl.create_image(
            queue.context,
            flags,
            fmt,
            shape=size,
            hostbuf=pixels,
            is_array=shape.endswith("Array"),
        )
    if shape.endswith("Array"):
        assert image.get_image_info(cl.image_info.ARRAY_SIZE) == size[-1]
    return image


@pytest.fixture(scope="module", params=tuple(_SHAPES))
def sample(request, device):
    from .cases import CANARY

    cl, queue = device
    name = request.param
    shape = _SHAPES[name]
    source = probes.build(construct_feature("opencl", name), "opencl")
    program = cl.Program(queue.context, source.source).build(options=["-cl-std=CL3.0"])
    kernel = cl.Kernel(program, source.entry)
    # Use the level-zero upload of the first sampled texture in the Vulkan harness.
    data = glsl_resources.texels(dict(dimension=shape, format="rgba32f"), 0)
    image = _image(cl, queue, shape, data)
    size = glsl_resources.extents(shape, 0)
    texels = np.frombuffer(data, np.float32).reshape(*reversed(size), 4)
    if shape.endswith("Array"):
        assert np.all(texels[0, ..., 0] != texels[1, ..., 0])
        texels = texels[1]
    # The remaining spatial coordinates are fixed at 0.5 in the probes.
    while texels.ndim > 2:
        texels = texels[len(texels) // 2]
    row = texels[:, 0]
    if name in ("texture-argument", "texture-in-helper"):
        row = row * 2

    # Stay off texel boundaries and cross both ends of the normalized range.
    n = execution.THREADS
    coords = ((np.arange(n) + 0.25) / n + np.resize([-1, 0, 1, 0], n)).astype(
        np.float32
    )
    flags = cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR

    def read(address):
        sampler = cl.Sampler(queue.context, True, address, cl.filter_mode.NEAREST)
        words = np.full(n + 1, CANARY, np.uint32)
        inputs, output = (
            cl.Buffer(queue.context, flags, hostbuf=x) for x in (coords, words)
        )
        kernel(queue, (n,), (1,), inputs, output, image, sampler)
        cl.enqueue_copy(queue, words, output).wait()
        after = np.empty_like(coords)
        cl.enqueue_copy(queue, after, inputs).wait()
        np.testing.assert_array_equal(after, coords)
        assert words[-1] == CANARY
        return words[:-1].view(np.float32)

    repeat = read(cl.addressing_mode.REPEAT)
    clamp = read(cl.addressing_mode.CLAMP_TO_EDGE)
    indices = np.floor(coords * len(row)).astype(int)
    np.testing.assert_array_equal(repeat, row[indices % len(row)])
    np.testing.assert_array_equal(clamp, row[indices.clip(0, len(row) - 1)])
    assert np.any(repeat != clamp)
    return name, source, coords, repeat


@pytest.mark.skipif(
    os.getenv("CROSSTL_CONFORMANCE_NATIVE") != "1",
    reason="requires native PoCL and lavapipe",
)
@pytest.mark.parametrize("target", ["glsl", "hlsl", "rust", "slang", "spirv", "wgsl"])
def test_translated_sampler_reads_match_pocl(tmp_path, sample, target):
    from . import runner as harness
    from .cases import Case

    name, source, coords, expected = sample
    code = runner.translate(
        source.source, source.suffix, runner.OUTPUT_BACKENDS[target], "opencl"
    )
    errors = []
    assembly = execution.as_spirv(target, code, diagnostics=errors)
    assert assembly, errors
    path = tmp_path / "translated.spvasm"
    path.write_text(assembly, encoding="utf-8")
    case = Case(
        id=f"opencl-{target}-{name}",
        cls="coverage",
        title=name,
        rule="Preserve the PoCL image read with normalized nearest repeat sampling",
        inputs=coords,
        out_dtype=np.float32,
        oracle=lambda _: expected,
        compare="bits",
        threads=len(coords),
        group=1,
        src=path,
        lang="spirv",
    )
    if target == "wgsl" and name == "texture-1d-array":
        # WGSL uses a single row of a 2D array. Supply the original resource
        # shape to the Vulkan host. The expected values still come from PoCL.
        case.row_texture_source = tmp_path / "shape.spvasm"
        shape = spirv_input.build(construct_feature("spirv", name))
        case.row_texture_source.write_text(shape.source, encoding="utf-8")
    [record] = harness.run_suite(
        [case],
        ["spirv"],
        ["strict"],
        harness.select_runtimes("vulkan-lavapipe", ["spirv"]),
        tmp_path,
        reference=True,
        environment=execution._assembly_environment("spirv", assembly),
    )
    assert record["outcome"] == "preserved", (
        f"PoCL pixel comparison {record['comparison']}"
        if record["outcome"] == "diverged"
        else record
    )
    assert record["execution"]["status"] == "executed"
