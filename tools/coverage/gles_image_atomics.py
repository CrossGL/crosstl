"""Verify the returned and stored words of the GLSL ES R32UI image atomics."""

from __future__ import annotations

import ctypes
import re
from contextlib import ExitStack

from . import gles_atomics

OPERATIONS = {
    "image" + key[0].upper() + key[1:]: key for key in gles_atomics.OPERATIONS
}
_IMAGE = re.compile(
    r"layout\(r32ui, (?:binding = \d+|CROSSGL_BINDING\(0, 3, \d+\))\) "
    r"uniform (?:highp )?uimage2D u0;"
)
_CALL = re.compile(r"\b(imageAtomic\w+)\(u0,")
_ARRAY = re.compile(r"\b(u?int) (\w+)\[\];")
_GL_UINT_IMAGE_2D = 0x9063
_GL_TEXTURE_2D = 0x0DE1
_GL_R32UI = 0x8236
_GL_READ_FRAMEBUFFER = 0x8CA8
_GL_RED_INTEGER = 0x8D94
_GL_UNSIGNED_INT = 0x1405
_U, _I = ctypes.c_uint, ctypes.c_int


def remaining(source, feature, *, native):
    """Check for the exact storage interface and leave unrelated resources visible."""
    if _ARRAY.findall(source) != [("int", "iin"), ("uint", "uin"), ("uint", "outp")]:
        return None
    calls = _CALL.findall(source)
    if native and calls != [feature]:
        return None
    if any(name not in OPERATIONS for name in calls):
        return None
    source = source.replace("precision highp uimage2D;", "")
    source = _IMAGE.sub("", source, count=1)
    return _CALL.sub("(", source)


def _bound(driver, shader, slot):
    """Query the ES image unit directly. ModernGL's sampler accessor does not handle uimage2D."""
    import moderngl

    if "u0" not in shader or not isinstance(shader["u0"], moderngl.Uniform):
        return False
    resource = shader["u0"]
    if resource.gl_type != _GL_UINT_IMAGE_2D or resource.array_length != 1:
        return False
    actual = _I(-1)
    get = driver._gl("glGetUniformiv", None, _U, _I, ctypes.POINTER(_I))
    get(shader.glo, resource.location, ctypes.byref(actual))
    return actual.value == slot


def _read(driver, context, frame, image):
    """Read one integer channel using ES entry points, preserving all 32 bits."""
    import numpy as np

    pixels = np.empty_like(image)
    bind = driver._gl("glBindFramebuffer", None, _U, _U)
    read = driver._gl("glReadPixels", None, _I, _I, _I, _I, _U, _U, ctypes.c_void_p)
    bind(_GL_READ_FRAMEBUFFER, frame.glo)
    try:
        height, width = image.shape
        read(0, 0, width, height, _GL_RED_INTEGER, _GL_UNSIGNED_INT, pixels.ctypes.data)
    finally:
        bind(_GL_READ_FRAMEBUFFER, 0)
    error = context.error
    if error != "GL_NO_ERROR":
        raise RuntimeError(error)
    return pixels


def _bind(driver, context, stack, slot, image):
    """ES requires immutable storage for an image unit. Set it before uploading the data."""
    height, width = image.shape
    texture = context.texture((width, height), 1, dtype="u4")
    stack.callback(texture.release)
    driver._gl("glBindTexture", None, _U, _U)(_GL_TEXTURE_2D, texture.glo)
    storage = driver._gl("glTexStorage2D", None, _U, _I, _U, _I, _I)
    storage(_GL_TEXTURE_2D, 1, _GL_R32UI, width, height)
    texture.write(image.tobytes())
    texture.bind_to_image(slot, read=True, write=True)
    frame = context.framebuffer(color_attachments=[texture])
    stack.callback(frame.release)
    return frame


def difference(context, driver, source, feature, *, output=False):
    """Compare the old values, final texels and guards to the same host calculation."""
    import numpy as np

    from . import execution, gles_compute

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
    initial = np.full(n + execution.WORDS, execution._UNWRITTEN, dtype=np.uint32)
    slot = 0 if output else 8
    with ExitStack() as stack:
        shader = context.compute_shader(source)
        stack.callback(shader.release)
        if not _bound(driver, shader, slot):
            raise gles_compute._UniformMismatch(
                f"expected one uimage2D at image unit {slot}"
            )
        frame = _bind(driver, context, stack, slot, image)
        if not np.array_equal(_read(driver, context, frame, image), image):
            raise RuntimeError("R32UI upload did not round trip")
        result, touched = gles_compute._dispatch(
            context,
            shader,
            [coords.tobytes(), values.tobytes()],
            initial.tobytes(),
            None,
        )
        observed = _read(driver, context, frame, image)
    if touched or result[4 * n :] != initial[n:].tobytes():
        return execution._BROKEN["memory-corruption"]
    if result[: 4 * n] != old.tobytes():
        return f"{execution.DIVERGED}\nThe returned words differ from the previous image contents."
    if not np.array_equal(observed, expected):
        y, x = np.argwhere(observed != expected)[0]
        return f"{execution.DIVERGED}\nImage texel ({x}, {y}) is {observed[y, x]}, expected {expected[y, x]}."
    return ""
