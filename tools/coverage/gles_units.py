"""Reflect sampler and image unit assignments in the current OpenGL ES context."""

import ctypes

_U, _I = ctypes.c_uint, ctypes.c_int


def bound(driver, shader, slot, name, count, uniform_type):
    """Query linked units directly. ModernGL cannot read every image and sampler type."""
    import moderngl

    if [key for key in shader if isinstance(shader[key], moderngl.Uniform)] != [name]:
        return False
    resource = shader[name]
    if resource.gl_type != uniform_type or resource.array_length != count:
        return False
    locate = driver._gl("glGetUniformLocation", _I, _U, ctypes.c_char_p)
    get = driver._gl("glGetUniformiv", None, _U, _I, ctypes.POINTER(_I))
    for index in range(count):
        identifier = f"{name}[{index}]" if count > 1 else name
        location = locate(shader.glo, identifier.encode())
        if location < 0:
            return False
        actual = _I(-1)
        get(shader.glo, location, ctypes.byref(actual))
        if actual.value != slot + index:
            return False
    return True
