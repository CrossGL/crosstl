"""OpenGL ES 3D, array, cube and buffer texture fixtures."""

from __future__ import annotations

import ctypes

TYPES = {
    "texture-3d": ("sampler3D", 0x8B5F),
    "texture-2d-array": ("sampler2DArray", 0x8DC1),
    "texture-cube": ("samplerCube", 0x8B60),
    "texture-cube-array": ("samplerCubeArray", 0x900C),
    "texel-buffer": ("samplerBuffer", 0x8DC2),
}
_LAYERS = {
    "texture-3d": 5,
    "texture-2d-array": 3,
    "texture-cube": 6,
    "texture-cube-array": 12,
}
_SIDE = 9
_GL_TEXTURE_BUFFER = 0x8C2A
_GL_TEXTURE_CUBE_MAP_ARRAY = 0x9009
_GL_RGBA32F = 0x8814
_GL_RGBA, _GL_FLOAT = 0x1908, 0x1406
_GL_ACTIVE_TEXTURE, _GL_TEXTURE0 = 0x84E0, 0x84C0
_GL_MAG_FILTER, _GL_MIN_FILTER = 0x2800, 0x2801
_U, _I = ctypes.c_uint, ctypes.c_int


def inputs(feature, size):
    """Exercise three cube faces without major-axis ties and all eight buffer texels."""
    import numpy as np

    if feature == "texel-buffer":
        return np.arange(size, dtype=np.float32) - 7.75
    values = np.array(
        [0.125, 0.375, 0.625, 0.875, 1.25, 1.75, 2.0, -1.25, -2.0, -2.75, -0.75],
        dtype=np.float32,
    )
    return np.resize(values, size)


def expected(feature, coordinates):
    """The first component of each nearest texel in the original texture."""
    import numpy as np

    if feature == "texel-buffer":
        return 1 + 4 * (coordinates.astype(np.int32) & 7)
    if feature.startswith("texture-cube"):
        # Directions are (x, 0.5, 1). +Z uses (x, -y), and the +/-X
        # faces use (-z, -y) and (z, -y), divided by the major axis.
        side = np.abs(coordinates) > 1
        major = np.maximum(np.abs(coordinates), 1)
        layer = np.where(side, np.where(coordinates > 0, 0, 1), 4)
        if feature == "texture-cube-array":
            layer += 6
        s = np.where(side, -np.sign(coordinates), coordinates)
        x = np.floor((1 + s / major) * _SIDE / 2)
        y = np.floor((1 - 0.5 / major) * _SIDE / 2)
    else:
        layer = 2 if feature == "texture-3d" else 1
        x = np.floor((coordinates % 1) * _SIDE)
        y = _SIDE // 2
    return 1 + 4 * (x + _SIDE * (y + _SIDE * layer))


def bind_target(driver, stack, slot, target):
    """Bind a texture target that ModernGL does not expose."""
    active, texture = _I(), _U()
    driver._gl("glGetIntegerv", None, _U, ctypes.POINTER(_I))(
        _GL_ACTIVE_TEXTURE, ctypes.byref(active)
    )
    activate = driver._gl("glActiveTexture", None, _U)
    activate(_GL_TEXTURE0 + slot)
    stack.callback(activate, active.value)
    driver._gl("glGenTextures", None, _I, ctypes.POINTER(_U))(1, ctypes.byref(texture))
    delete = driver._gl("glDeleteTextures", None, _I, ctypes.POINTER(_U))
    stack.callback(delete, 1, ctypes.byref(texture))
    driver._gl("glBindTexture", None, _U, _U)(target, texture.value)
    return texture.value


def bind(context, driver, stack, feature, slot, shift):
    """Fill all layers and components with distinct exactly representable floats."""
    import moderngl
    import numpy as np

    if feature == "texel-buffer":
        buffer = context.buffer(
            (np.arange(1, 33, dtype=np.float32) + np.float32(shift)).tobytes()
        )
        stack.callback(buffer.release)
        bind_target(driver, stack, slot, _GL_TEXTURE_BUFFER)
        driver._gl("glTexBuffer", None, _U, _U, _U)(
            _GL_TEXTURE_BUFFER, _GL_RGBA32F, buffer.glo
        )
        return

    layers = _LAYERS[feature]
    data = np.arange(1, _SIDE * _SIDE * 4 * layers + 1, dtype=np.float32) + np.float32(
        shift
    )
    if feature == "texture-cube-array":
        target = _GL_TEXTURE_CUBE_MAP_ARRAY
        bind_target(driver, stack, slot, target)
        storage = driver._gl("glTexStorage3D", None, _U, _I, _U, _I, _I, _I)
        storage(target, 1, _GL_RGBA32F, _SIDE, _SIDE, layers)
        upload = driver._gl(
            "glTexSubImage3D",
            None,
            _U,
            _I,
            _I,
            _I,
            _I,
            _I,
            _I,
            _I,
            _U,
            _U,
            ctypes.c_void_p,
        )
        upload(
            target,
            0,
            0,
            0,
            0,
            _SIDE,
            _SIDE,
            layers,
            _GL_RGBA,
            _GL_FLOAT,
            data.ctypes.data,
        )
        parameter = driver._gl("glTexParameteri", None, _U, _U, _I)
        for kind in (_GL_MAG_FILTER, _GL_MIN_FILTER):
            parameter(target, kind, moderngl.NEAREST)
        return

    if feature == "texture-cube":
        texture = context.texture_cube((_SIDE, _SIDE), 4, data.tobytes(), dtype="f4")
    else:
        make = context.texture3d if feature == "texture-3d" else context.texture_array
        texture = make((_SIDE, _SIDE, layers), 4, data.tobytes(), dtype="f4")
    stack.callback(texture.release)
    texture.filter = moderngl.NEAREST, moderngl.NEAREST
    texture.use(slot)
