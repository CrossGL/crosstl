"""Compare raw ES and OpenCL image programs on separately allocated resources."""

from __future__ import annotations

from contextlib import ExitStack

from . import gles_compute, gles_images
from . import gles_opencl_image_layout as layout
from . import gles_samplers, gles_shapes, gles_units, opencl_compute, storage_writes

STORAGE = {
    "storage-image": "OpTypeImage OpImageWrite",
    "storage-image-array": "OpImageWrite Dim.2D",
    "storage-image-3d": "OpImageWrite Dim.3D",
    "storage-texel-buffer": "OpImageWrite Dim.Buffer Capability.ImageBuffer",
    "read-write-image": "OpImageRead OpImageWrite Dim.2D",
    "integer-storage-image": "OpImageWrite ImageFormat.R32ui Dim.2D",
    "unorm-storage-image": "OpImageWrite ImageFormat.Rgba8 Dim.2D",
}
GROUPS = {
    **STORAGE,
    "sampled-texture": "OpTypeSampledImage OpImageSampleExplicitLod",
    "texture-in-helper": "OpFunctionCall OpTypeImage Dim.2D",
    "texture-argument": "OpFunctionCall OpFunctionParameter Dim.2D",
    "texture-2d-array": "OpTypeImage Dim.2D",
    "texture-3d": "OpTypeImage Dim.3D",
    "texel-buffer": "OpTypeImage Dim.Buffer Capability.SampledBuffer",
}
_SHIFT = 65536


class UploadError(RuntimeError):
    """The host cannot verify the contents before dispatch."""


def available(device, name):
    """Require optional 3D stores and read-write images before attempting a build."""
    if not device.image_support:
        return False
    required = {
        "storage-image-3d": "__opencl_c_3d_image_writes",
        "read-write-image": "__opencl_c_read_write_images",
    }.get(name)
    return not required or any(
        item.name == required for item in getattr(device, "opencl_c_features", ())
    )


def kernel(source, name, *, native):
    access = "read_only"
    if name in STORAGE:
        access = "read_write" if name == "read-write-image" else "write_only"
    return layout.kernel(source, dimension(name), native=native, access=access)


def dimension(name):
    if name in STORAGE and (write := storage_writes.by_name(name)):
        return write[1][0]
    return {
        "texture-2d-array": "2DArray",
        "texture-3d": "3D",
        "texel-buffer": "Buffer",
    }.get(name, "2D")


def _samples(name):
    """Sample every column with repeat and clamp, off the nearest-texel ties."""
    import numpy as np

    from .execution import THREADS

    dim = dimension(name)
    shape = {"Buffer": (8,), "2D": (9, 9), "2DArray": (3, 9, 9), "3D": (5, 9, 9)}[dim]
    if dim == "Buffer":
        coords = gles_shapes.inputs(name, THREADS)
    else:
        coords = (np.arange(THREADS, dtype=np.float32) + 0.25) / THREADS
        coords += np.resize([-1, 0, 1, 0], THREADS)
    for shift in (0, _SHIFT):
        data = np.arange(1, 4 * int(np.prod(shape)) + 1, dtype=np.float32) + np.float32(
            shift
        )
        data = data.reshape(*shape, 4)
        if dim == "Buffer":
            values = data[coords.astype(np.int32) & 7, 0]
        else:
            width = shape[-1]
            index = np.floor(coords * width).astype(np.int32)
            column = index.clip(0, width - 1) if shift else index % width
            # y=1/2, array layer 1 and z=1/2 all select their middle slice.
            row = data.reshape(-1, width, 4)
            values = row[len(row) // 2, column, 0]
        if name in ("texture-in-helper", "texture-argument"):
            values *= 2
        yield coords, data, shift, values.view(np.uint32)


def expected(name):
    import numpy as np

    if name in STORAGE:
        _, _, _, (texels,), _, words = gles_images._storage(name)
        return _combined(words, texels)
    return np.concatenate([words for *_, words in _samples(name)])


def _combined(words, texels):
    """Preserve all components, including raw normalized bytes and the unsigned format."""
    import numpy as np

    return np.concatenate((words, np.frombuffer(texels.tobytes(), np.uint32)))


def _guarded(count):
    import numpy as np

    from .execution import _UNWRITTEN

    return np.full(count + opencl_compute._GUARD_WORDS, _UNWRITTEN, np.uint32)


def _image(queue, data, dim, fmt, flags):
    """Return an image and a blocking reader of its complete backing storage."""
    import numpy as np
    import pyopencl as cl

    shape = data.shape[:-1][::-1]
    if dim == "Buffer":
        desc = cl.ImageDescriptor()
        desc.image_type = cl.mem_object_type.IMAGE1D_BUFFER
        desc.shape = (data.size // 4,)
        buffer = cl.Buffer(
            queue.context,
            cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR,
            hostbuf=data,
        )
        desc.buffer = buffer
        image = cl.Image(queue.context, flags, fmt, desc=desc)
        storage, kwargs = buffer, {}
    else:
        image = cl.create_image(
            queue.context,
            flags | cl.mem_flags.COPY_HOST_PTR,
            fmt,
            shape=shape,
            is_array=dim == "2DArray",
            hostbuf=data,
        )
        storage = image
        kwargs = {"origin": (0, 0, 0), "region": shape + (1,) * (3 - len(shape))}

    def read():
        found = np.empty_like(data)
        cl.enqueue_copy(queue, found, storage, **kwargs).wait()
        return found

    if read().tobytes() != data.tobytes():
        raise UploadError("OpenCL image upload did not round trip")
    return image, read


def _cl_storage(queue, kernel, name, native):
    import numpy as np
    import pyopencl as cl

    dim, fmt, (data,), _, (inputs,), words = gles_images._storage(name)
    order = cl.channel_order.R if fmt.startswith("r32") else cl.channel_order.RGBA
    kind = {
        "r32ui": cl.channel_type.UNSIGNED_INT32,
        "r32f": cl.channel_type.FLOAT,
        "rgba32f": cl.channel_type.FLOAT,
        "rgba8": cl.channel_type.UNORM_INT8,
    }[fmt]
    flags = (
        cl.mem_flags.READ_WRITE
        if name == "read-write-image"
        else cl.mem_flags.WRITE_ONLY
    )
    image, read = _image(queue, data, dim, cl.ImageFormat(order, kind), flags)
    # The original programs all write a fixed address. Only one work
    # item can be submitted without introducing a write/write race.
    result = opencl_compute._run_buffers(
        queue,
        kernel,
        [np.frombuffer(inputs, np.float32)],
        _guarded(len(words)),
        ((1,), (1,)),
        prefix=() if native else (image,),
        suffix=(image,) if native else (),
    )
    return None if result is None else _combined(result, read())


def cl_launch(queue, source, name, *, native):
    import numpy as np
    import pyopencl as cl

    dim = dimension(name)
    kernel = opencl_compute._kernel(queue, source)
    if name in STORAGE:
        return _cl_storage(queue, kernel, name, native)
    fmt = cl.ImageFormat(cl.channel_order.RGBA, cl.channel_type.FLOAT)
    results = []
    for coords, data, shift, _ in _samples(name):
        image, read = _image(queue, data, dim, fmt, cl.mem_flags.READ_ONLY)
        args = [image]
        if dim != "Buffer":
            mode = (
                cl.addressing_mode.CLAMP_TO_EDGE if shift else cl.addressing_mode.REPEAT
            )
            args.append(cl.Sampler(queue.context, True, mode, cl.filter_mode.NEAREST))
        result = opencl_compute._run_buffers(
            queue,
            kernel,
            [coords],
            _guarded(len(coords)),
            ((len(coords),), (1,)),
            prefix=() if native else args,
            suffix=args if native else (),
        )
        if result is None or read().tobytes() != data.tobytes():
            return None
        results.append(result)
    return np.concatenate(results)


def _es_samples(context, driver, shader, name, dim, slot):
    import moderngl
    import numpy as np

    uniform = (
        gles_shapes.TYPES[name][1]
        if name in gles_shapes.TYPES
        else gles_samplers._GL_SAMPLER_2D
    )
    if not gles_units.bound(driver, shader, slot, "tex", 1, uniform):
        raise gles_compute._UniformMismatch(f"expected {dim} sampler at unit {slot}")
    results = []
    for coords, data, shift, _ in _samples(name):
        with ExitStack() as stack:
            if dim == "Buffer":
                gles_shapes.bind(context, driver, stack, name, slot, shift)
            else:
                make = {
                    "2D": context.texture,
                    "2DArray": context.texture_array,
                    "3D": context.texture3d,
                }[dim]
                texture = make(data.shape[:-1][::-1], 4, data.tobytes(), dtype="f4")
                stack.callback(texture.release)
                texture.filter = moderngl.NEAREST, moderngl.NEAREST
                texture.repeat_x = texture.repeat_y = not shift
                texture.use(slot)
            initial = _guarded(len(coords))
            result, changed = gles_compute._dispatch(
                context, shader, [coords.tobytes()], initial.tobytes(), None
            )
        if len(result) != initial.nbytes:
            raise RuntimeError("incomplete ES sampling readback")
        words = np.frombuffer(result, np.uint32)
        if changed or not np.array_equal(words[len(coords) :], initial[len(coords) :]):
            return None
        results.append(words[: len(coords)])
    return np.concatenate(results)


def _es_storage(context, driver, source, name, native):
    import numpy as np

    result = gles_images._readbacks(
        context, driver, source, name, gles_images._storage(name), 4 if native else 2
    )
    if result is None:
        return None
    data, (texels,) = result
    return _combined(np.frombuffer(data, np.uint32), texels)


def es_launch(driver, job, version):
    from . import execution

    source, name = job["opencl_pair"], job["feature"]
    dim = dimension(name)
    valid = layout.es(source, dim, storage=name in STORAGE)
    if (
        job.get("wide")
        or job["first_binding"] != 0
        or tuple(job["inputs"]) != ("fin",)
        or job["output"] != "float"
        or valid is None
    ):
        return {"unrun": "unverified ES image layout or indexing"}
    if not valid:
        return {"version": version, "wrong": execution.REBOUND}
    try:
        import moderngl
    except ImportError as error:
        return {"unrun": str(error)}
    try:
        context = moderngl.get_context()
        native = job.get("native", False)
        if name in STORAGE:
            words = _es_storage(context, driver, source, name, native)
        else:
            with ExitStack() as stack:
                shader = context.compute_shader(source)
                stack.callback(shader.release)
                words = _es_samples(
                    context, driver, shader, name, dim, 3 if native else 2
                )
    except gles_compute._UniformMismatch as error:
        return {"version": version, "wrong": execution.REBOUND, "log": str(error)}
    except (RuntimeError, moderngl.Error) as error:
        return {"unrun": str(error)}
    if words is None:
        return {"version": version, "wrong": execution._BROKEN["memory-corruption"]}
    return {"version": version, "words": words.tolist()}
