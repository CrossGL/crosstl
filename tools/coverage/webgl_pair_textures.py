"""Supply the WebGL fixture to an independent desktop GL or ES fragment."""

import ctypes as ct

from . import gles_shapes, gles_units, webgl_textures

_U, _I, _P = ct.c_uint, ct.c_int, ct.c_void_p
_RGBA32F, _RGBA, _FLOAT = 0x8814, 0x1908, 0x1406
_POSITIVE_X = 0x8515
# Binding target, linked sampler type and layer or face count.
_KINDS = {
    "2D": (0x0DE1, 0x8B5E, 1),
    "3D": (0x806F, 0x8B5F, 3),
    "2D_ARRAY": (0x8C1A, 0x8DC1, 3),
    "CUBE": (0x8513, 0x8B60, 6),
}


def field(spec):
    _, kind, _ = _KINDS[spec["kind"]]
    key = spec["sampler"] + ("[0]" if spec["count"] > 1 else "")
    # A loose sampler has no block index, byte offset, array or matrix stride.
    return key, (kind, spec["count"], -1, -1, -1, -1, 0)


def _pixels(unit, level, width, height, first, layers):
    values = (ct.c_float * (4 * width * height * layers))()
    i = 0
    for z in range(first, first + layers):
        for y in range(height):
            for x in range(width):
                values[i : i + 4] = webgl_textures._texel(
                    x, y, unit=unit, level=level, layer=z
                )
                i += 4
    return values


def _upload(driver, stack, unit, spec, *, base=1):
    gl = driver._gl
    target, _, layers = _KINDS[spec["kind"]]
    width, height, levels = spec["width"], spec["height"], spec["levels"]
    gles_shapes.bind_target(driver, stack, unit + base, target)
    parameter = gl("glTexParameteri", None, _U, _U, _I)
    parameter(target, 0x2801, 0x2700)  # nearest mip and texel
    parameter(target, 0x2800, 0x2600)  # nearest magnification
    for axis in (0x2802, 0x2803):
        parameter(target, axis, 0x812F)  # clamp to edge
    if spec["kind"] in {"3D", "2D_ARRAY"}:
        # Both of these resources have only a base level.
        storage = gl("glTexStorage3D", None, _U, _I, _U, _I, _I, _I)
        upload = gl("glTexSubImage3D", None, _U, _I, _I, _I, _I, _I, _I, _I, _U, _U, _P)
        storage(target, levels, _RGBA32F, width, height, layers)
        data = _pixels(unit, 0, width, height, 0, layers)
        upload(target, 0, 0, 0, 0, width, height, layers, _RGBA, _FLOAT, data)
        return

    storage = gl("glTexStorage2D", None, _U, _I, _U, _I, _I)
    upload = gl("glTexSubImage2D", None, _U, _I, _I, _I, _I, _I, _U, _U, _P)
    storage(target, levels, _RGBA32F, width, height)
    for level in range(levels):
        w, h = max(1, width >> level), max(1, height >> level)
        for face in range(layers):
            image = target if layers == 1 else _POSITIVE_X + face
            data = _pixels(unit, level, w, h, face, 1)
            upload(image, level, 0, 0, w, h, _RGBA, _FLOAT, data)


def bind_es(driver, program, stack, spec):
    """The ES input explicitly binds one sampler2D to unit eight."""
    args = driver, program, 8, "u0", 1, _KINDS["2D"][1]
    if (
        spec["sampler"] != "u0"
        or spec["count"] != 1
        or spec["kind"] != "2D"
        or not gles_units.bound(*args)
    ):
        return False
    _upload(driver, stack, 0, spec, base=8)
    return gles_units.bound(*args)


def bind(driver, program, stack, spec):
    """Move each sampler off unit zero and verify every element after binding."""
    gl = driver._gl
    name, count = spec["sampler"], spec["count"]
    _, kind, _ = _KINDS[spec["kind"]]
    location = gl("glGetUniformLocation", _I, _U, ct.c_char_p)
    read = gl("glGetUniformiv", None, _U, _I, ct.POINTER(_I))
    assign = gl("glProgramUniform1i", None, _U, _I, _I)
    for unit in range(count):
        key = name if count == 1 else f"{name}[{unit}]"
        slot = location(program.glo, key.encode())
        if slot < 0:
            return False
        initial = _I(-1)
        read(program.glo, slot, ct.byref(initial))
        if initial.value != 0:
            return False
        assign(program.glo, slot, unit + 1)
        _upload(driver, stack, unit, spec)
    return gles_units.bound(driver, program, 1, name, count, kind)
