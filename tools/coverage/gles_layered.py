"""Bind OpenGL ES storage images with multiple layers or a buffer backing."""

from __future__ import annotations

import ctypes

from . import gles_shapes

# Image dimensions in storage_writes, texture target and reflected uniform type.
TYPES = {
    "3D": (0x806F, 0x904E),
    "2DArray": (0x8C1A, 0x9053),
    "Buffer": (0x8C2A, 0x9051),
}
_GL_FRAMEBUFFER_COMPLETE = 0x8CD5
_GL_READ_FRAMEBUFFER, _GL_COLOR_ATTACHMENT0 = 0x8CA8, 0x8CE0
_GL_WRITE_ONLY, _GL_RGBA, _GL_FLOAT = 0x88B9, 0x1908, 0x1406
_U, _I = ctypes.c_uint, ctypes.c_int


def _layers(driver, stack, texture, target, data, internal):
    """Use immutable storage and read each layer through the same framebuffer."""
    import numpy as np

    depth, height, width, _ = data.shape
    storage = driver._gl("glTexStorage3D", None, _U, _I, _U, _I, _I, _I)
    storage(target, 1, internal, width, height, depth)
    upload = driver._gl(
        "glTexSubImage3D", None, _U, _I, _I, _I, _I, _I, _I, _I, _U, _U, ctypes.c_void_p
    )
    upload(
        target, 0, 0, 0, 0, width, height, depth, _GL_RGBA, _GL_FLOAT, data.ctypes.data
    )
    frame = _U()
    driver._gl("glGenFramebuffers", None, _I, ctypes.POINTER(_U))(
        1, ctypes.byref(frame)
    )
    delete = driver._gl("glDeleteFramebuffers", None, _I, ctypes.POINTER(_U))
    stack.callback(delete, 1, ctypes.byref(frame))
    bind = driver._gl("glBindFramebuffer", None, _U, _U)
    attach = driver._gl("glFramebufferTextureLayer", None, _U, _U, _U, _I, _I)
    status = driver._gl("glCheckFramebufferStatus", _U, _U)
    pixels = driver._gl("glReadPixels", None, _I, _I, _I, _I, _U, _U, ctypes.c_void_p)

    def read():
        result = np.empty_like(data)
        bind(_GL_READ_FRAMEBUFFER, frame.value)
        try:
            for z, layer in enumerate(result):
                attach(_GL_READ_FRAMEBUFFER, _GL_COLOR_ATTACHMENT0, texture, 0, z)
                if status(_GL_READ_FRAMEBUFFER) != _GL_FRAMEBUFFER_COMPLETE:
                    raise RuntimeError(f"incomplete layer {z} readback framebuffer")
                pixels(0, 0, width, height, _GL_RGBA, _GL_FLOAT, layer.ctypes.data)
        finally:
            bind(_GL_READ_FRAMEBUFFER, 0)
        return result

    return read


def bind(driver, context, stack, slot, dimension, image, internal):
    """Return a reader for this image, usable before and after dispatch."""
    import numpy as np

    target, _ = TYPES[dimension]
    texture = gles_shapes.bind_target(driver, stack, slot, target)
    layered = dimension != "Buffer"
    if layered:
        reader = _layers(driver, stack, texture, target, image, internal)
    else:
        buffer = context.buffer(image.tobytes())
        stack.callback(buffer.release)
        driver._gl("glTexBuffer", None, _U, _U, _U)(target, internal, buffer.glo)

        def reader():
            return np.frombuffer(buffer.read(), dtype=image.dtype).reshape(image.shape)

    unit = driver._gl(
        "glBindImageTexture", None, _U, _U, _I, ctypes.c_ubyte, _I, _U, _U
    )
    unit(slot, texture, 0, layered, 0, _GL_WRITE_ONLY, internal)

    def read():
        result = reader()
        error = context.error
        if error != "GL_NO_ERROR":
            raise RuntimeError(error)
        return result

    return read
