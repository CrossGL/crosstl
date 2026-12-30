"""Compare OpenGL ES storage images and the old words returned by image atomics."""

from __future__ import annotations

import ctypes
import re
from contextlib import ExitStack
from functools import partial
from typing import NamedTuple

from . import (
    gles_atomics,
    gles_image_functions,
    gles_layered,
    gles_units,
    storage_writes,
)

OPERATIONS = {
    "image" + key[0].upper() + key[1:]: key for key in gles_atomics.OPERATIONS
}
LAYERED = {"storage-image-3d", "storage-image-array", "storage-texel-buffer"}
STORAGE = LAYERED | {
    "storage-image",
    "unorm-storage-image",
    "integer-storage-image",
    "read-write-image",
    "array-of-images",
}
FUNCTIONS = set(gles_image_functions.SIGNATURES)
PROBES = set(OPERATIONS) | STORAGE | FUNCTIONS
_IMAGE = re.compile(
    r"layout\((r32ui|rgba32f|rgba8|r32f), (?:binding = \d+|CROSSGL_BINDING\(0, [23], \d+\))\) "
    r"(?:(?:read|write)only )?uniform (?:highp )?(?:(?:read|write)only )?(u?image2D|image3D|image2DArray|imageBuffer) (?:u0|img)(?:\[\d+\])?;"
)
_CALL = re.compile(
    r"\b(image(?:Atomic\w+|Load|Size|Store))\((?:u0|img)(?:\[[01]\])?(?=[,)])"
)
_ARRAY = re.compile(r"\b(u?int|float|ivec2|vec4) (\w+)\[\];")
_GL_UINT_IMAGE_2D = 0x9063
_GL_IMAGE_2D = 0x904D
_GL_TEXTURE_2D = 0x0DE1
_GL_READ_FRAMEBUFFER = 0x8CA8
_GL_RED_INTEGER = 0x8D94
_GL_UNSIGNED_INT = 0x1405
_U, _I = ctypes.c_uint, ctypes.c_int


class _Format(NamedTuple):
    internal: int
    channels: int
    dtype: str
    read_format: int
    read_type: int
    uniform: int = _GL_IMAGE_2D


_GL_RGBA, _GL_RED = 0x1908, 0x1903
_GL_FLOAT, _GL_UNSIGNED_BYTE = 0x1406, 0x1401
_FORMATS = {
    "r32ui": _Format(
        0x8236, 1, "u4", _GL_RED_INTEGER, _GL_UNSIGNED_INT, _GL_UINT_IMAGE_2D
    ),
    "r32f": _Format(0x822E, 1, "f4", _GL_RED, _GL_FLOAT),
    "rgba32f": _Format(0x8814, 4, "f4", _GL_RGBA, _GL_FLOAT),
    "rgba8": _Format(0x8058, 4, "f1", _GL_RGBA, _GL_UNSIGNED_BYTE),
}


def input_names(feature):
    if feature in FUNCTIONS:
        return tuple(name for _, name in gles_image_functions.BUFFERS[feature][:-1])
    return ("iin", "uin") if feature in OPERATIONS else ("fin",)


def _type(fmt, dimension):
    return ("uimage" if fmt == "r32ui" else "image") + dimension


def remaining(source, feature, *, native):
    """Check for the exact storage interface and leave unrelated resources visible."""
    calls = _CALL.findall(source)
    write = storage_writes.by_name(feature)
    if feature in FUNCTIONS:
        if _ARRAY.findall(source) != gles_image_functions.BUFFERS[feature]:
            return None
        if native and calls != [feature]:
            return None
        if any(call not in FUNCTIONS for call in calls):
            return None
    elif feature in OPERATIONS:
        if _ARRAY.findall(source) != [
            ("int", "iin"),
            ("uint", "uin"),
            ("uint", "outp"),
        ]:
            return None
        if (native and calls != [feature]) or any(
            name not in OPERATIONS for name in calls
        ):
            return None
    else:
        if _ARRAY.findall(source) != [("float", "fin"), ("float", "outp")]:
            return None
        operations = ["imageStore"] if write else ["imageStore", "imageLoad"]
        if native and calls != operations:
            return None
        if any(name not in ("imageStore", "imageLoad") for name in calls):
            return None
    if feature in FUNCTIONS:
        dimension, fmt = "2D", "rgba32f"
    elif write:
        dimension, fmt, _, _ = write[1]
    else:
        dimension, fmt = "2D", "r32ui" if feature in OPERATIONS else "r32f"
    spelling = _type(fmt, dimension)
    if native:
        match = _IMAGE.search(source)
        if not match or match.groups() != (fmt, spelling):
            return None
        if feature in FUNCTIONS and (
            "binding = 8)" not in match[0]
            or gles_image_functions.access(feature) not in match[0]
        ):
            return None
        if feature in LAYERED and (
            "writeonly" not in match[0] or "binding = 4)" not in match[0]
        ):
            return None
    source = source.replace(f"precision highp {spelling};", "")
    source = _IMAGE.sub("", source, count=1)
    return _CALL.sub("(", source)


def _read(driver, context, frame, image, layout):
    """Read through ES entry points in the exact scalar representation of the image."""
    import numpy as np

    pixels = np.empty_like(image)
    bind = driver._gl("glBindFramebuffer", None, _U, _U)
    read = driver._gl("glReadPixels", None, _I, _I, _I, _I, _U, _U, ctypes.c_void_p)
    bind(_GL_READ_FRAMEBUFFER, frame.glo)
    try:
        height, width = image.shape[:2]
        read(
            0,
            0,
            width,
            height,
            layout.read_format,
            layout.read_type,
            pixels.ctypes.data,
        )
    finally:
        bind(_GL_READ_FRAMEBUFFER, 0)
    error = context.error
    if error != "GL_NO_ERROR":
        raise RuntimeError(error)
    return pixels


def _bind(driver, context, stack, slot, image, layout):
    """ES requires immutable storage for an image unit. Set it before uploading the data."""
    height, width = image.shape[:2]
    texture = context.texture((width, height), layout.channels, dtype=layout.dtype)
    stack.callback(texture.release)
    driver._gl("glBindTexture", None, _U, _U)(_GL_TEXTURE_2D, texture.glo)
    storage = driver._gl("glTexStorage2D", None, _U, _I, _U, _I, _I)
    storage(_GL_TEXTURE_2D, 1, layout.internal, width, height)
    texture.write(image.tobytes())
    texture.bind_to_image(slot, read=True, write=True)
    frame = context.framebuffer(color_attachments=[texture])
    stack.callback(frame.release)
    return frame


def _atomic(feature):
    """Compute the old words and final image for the atomic memory functions."""
    import numpy as np

    from . import execution

    n = execution.THREADS
    width, height = n + 3, n + 5
    image = (
        np.arange(width * height, dtype=np.uint32).reshape(height, width)
        ^ execution._UNWRITTEN
    )
    # Each invocation reads adjacent input words. The resulting diagonal visits
    # n distinct texels, with room for guard texels on all sides.
    coords = np.arange(n + execution.SPAN, dtype=np.int32) % (n + 1) + 1
    pixels = coords[1 : n + 1], coords[:n]
    old = image[pixels]
    values = execution.inputs("uin", atomic=True)
    values[:n:8] = old[::8]
    expected = image.copy()
    expected[pixels] = gles_atomics.expected(OPERATIONS[feature], values, old)
    return "2D", "r32ui", [image], [expected], [coords.tobytes(), values.tobytes()], old


def _storage(feature):
    """One invocation writes a single texel. A second would race for the same address."""
    import numpy as np

    from . import execution

    write = storage_writes.by_name(feature)
    if write:
        value, (dimension, fmt, layer, texel) = write
    else:
        value, dimension, fmt = 0.75, "2D", "r32f"
    count = 2 if feature == "array-of-images" else 1
    layout = _FORMATS[fmt]
    dtype = "u1" if fmt == "rgba8" else layout.dtype
    # Distinguish a read from the wrong texel from a store to the wrong texel.
    shape = count, 5, 7, layout.channels
    if feature in LAYERED:
        shape = (
            (count, 1, 1, 7, layout.channels)
            if dimension == "Buffer"
            else (count, 3, 5, 7, layout.channels)
        )
    images = np.arange(1, 1 + np.prod(shape), dtype=dtype).reshape(shape)
    expected = [image.copy() for image in images]
    if write:
        at = (layer, 0, 0) if feature in LAYERED else (0, 0)
        expected[-1][at] = np.frombuffer(texel, dtype=dtype)
    else:
        expected[-1][0, 0] = images[0][0, 0] + value
    data = execution.inputs("fin")
    data[0] = value
    return (
        dimension,
        fmt,
        images,
        expected,
        [data.tobytes()],
        np.zeros(1, dtype=np.uint32),
    )


def difference(context, driver, source, feature, *, output=False):
    """Require all output words and images to match the independent host calculation."""
    if feature in FUNCTIONS:
        for alternate in (False, True):
            case = gles_image_functions.data(feature, alternate)
            if detail := _check(context, driver, source, feature, output, case):
                return detail
        return ""
    case = _atomic(feature) if feature in OPERATIONS else _storage(feature)
    return _check(context, driver, source, feature, output, case)


def _readbacks(context, driver, source, feature, case, slot):
    """Collect the scalar output and every texel for either direct or mixed checks."""
    import numpy as np

    from . import execution, gles_compute

    dimension, fmt, images, _, inputs, words = case
    count = len(images)
    initial = np.full(
        words.size + execution.WORDS, execution._UNWRITTEN, dtype=np.uint32
    )
    layout = _FORMATS[fmt]
    name = "img" if feature in STORAGE else "u0"
    uniform = gles_layered.TYPES[dimension][1] if feature in LAYERED else layout.uniform
    spelling = _type(fmt, dimension)
    with ExitStack() as stack:
        shader = context.compute_shader(source)
        stack.callback(shader.release)
        declarations = list(_IMAGE.finditer(source))
        if (
            len(declarations) != 1
            or declarations[0].groups() != (fmt, spelling)
            or (
                feature in FUNCTIONS
                and gles_image_functions.access(feature) not in declarations[0][0]
            )
            or not gles_units.bound(driver, shader, slot, name, count, uniform)
        ):
            raise gles_compute._UniformMismatch(
                f"expected {count} {fmt} image(s) at unit {slot}"
            )
        readers = []
        for index, image in enumerate(images):
            if feature in LAYERED:
                read = gles_layered.bind(
                    driver, context, stack, slot, dimension, image, layout.internal
                )
            else:
                frame = _bind(driver, context, stack, slot + index, image, layout)
                read = partial(_read, driver, context, frame, image, layout)
            if not np.array_equal(read(), image):
                raise RuntimeError(f"{fmt} upload did not round trip")
            readers.append(read)
        result, touched = gles_compute._dispatch(
            context, shader, inputs, initial.tobytes(), None, groups=len(words)
        )
        observed = [read() for read in readers]
    if touched or result[words.nbytes :] != initial[words.size :].tobytes():
        return None
    return result[: words.nbytes], observed


def _check(context, driver, source, feature, output, case):
    import numpy as np

    from . import execution

    slot = 0 if output else (4 if feature in STORAGE else 8)
    readbacks = _readbacks(context, driver, source, feature, case, slot)
    if readbacks is None:
        return execution._BROKEN["memory-corruption"]
    result, observed = readbacks
    _, _, _, expected, _, words = case
    if result != words.tobytes():
        message = (
            "The returned words differ from the previous image contents."
            if feature in OPERATIONS
            else gles_image_functions.MISMATCH.get(
                feature, "Expected a zero output word."
            )
        )
        return f"{execution.DIVERGED}\n{message}"
    if feature in LAYERED:
        # Each depth slice or array layer is one 2D image. A texture buffer
        # is a single row in image zero.
        observed, expected = observed[0], expected[0]
    for index, (found, wanted) in enumerate(zip(observed, expected)):
        if not np.array_equal(found, wanted):
            y, x = np.argwhere(found != wanted)[0, :2]
            return f"{execution.DIVERGED}\nImage texel ({x}, {y}) in image {index} is {found[y, x]}, expected {wanted[y, x]}."
    return ""
