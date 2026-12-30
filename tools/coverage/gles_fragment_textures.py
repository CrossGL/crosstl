"""Direct OpenGL ES fragment samples with implicit LOD, projection and signed offsets."""

import ctypes

from .model import Param, Signature, Type

_U, _I, _PTR = ctypes.c_uint, ctypes.c_int, ctypes.c_void_p
_TEXTURE0, _ACTIVE_TEXTURE, _TEXTURE_2D = 0x84C0, 0x84E0, 0x0DE1
_RGBA32F, _RGBA, _FLOAT = 0x8814, 0x1908, 0x1406
_SAMPLER_2D, _ACTIVE_UNIFORMS = 0x8B5E, 0x8B86


def _signature(width, offset=False):
    params = (Param(Type("", opaque="sampler2D")), Param(Type("float", (width,))))
    if offset:
        params += (Param(Type("int", (2,)), "const"),)
    return Signature(Type("float", (4,)), params)


SIGNATURES = {
    "texture": _signature(2),
    "textureOffset": _signature(2, True),
    "textureProj": _signature(3),
    "textureProjOffset": _signature(3, True),
}


def accepts(feature, *, pair=False):
    return (
        (feature.language == "gles" or pair and feature.language == "glsl")
        and feature.stage == "fragment"
        and feature.category == "function"
        and feature.name in SIGNATURES
        and feature.crossgl == feature.name
        and feature.signature == SIGNATURES[feature.name]
        and not (
            feature.spelling
            or feature.counterpart
            or feature.extension
            or feature.target
        )
    )


def source(name, dialect):
    """A separate colour per fragment replaces the shared storage-buffer output."""
    uv = dialect.stage_input("uv")
    coord = f"vec3({uv}, 2.0)" if "Proj" in name else uv
    offset = ", ivec2(1, -1)" if name.endswith("Offset") else ""
    return dialect.fragment(
        [],
        [f"vec4 sampled = {name}(u0, {coord}{offset});"],
        declarations=[dialect.uniform("sampler2D", "u0", 8, "")],
        inputs=[("vec2", "uv")],
        fragment_color="sampled",
    )


def remaining(text, output):
    # Round trips retain unit eight. The independent CrossGL shader declares
    # its first sampler without a binding, so the generator assigns unit zero.
    declaration = (
        "layout(binding = 0) uniform sampler2D u0;"
        if output
        else "layout(binding = 8) uniform highp sampler2D u0;"
    )
    if declaration not in text:
        return None
    return text.replace(declaration, "", 1).replace("precision highp sampler2D;", "", 1)


def _bound(driver, program, unit):
    gl = driver._gl
    count = _I()
    driver.glGetProgramiv(program, _ACTIVE_UNIFORMS, ctypes.byref(count))
    if count.value != 2:  # reverse in the companion vertex shader and u0
        return False
    query = gl("glGetActiveUniform", None, _U, _U, _I, _PTR, _PTR, _PTR, _PTR)
    name = ctypes.create_string_buffer(32)
    size, kind = _I(), _U()
    for index in range(count.value):
        query(
            program,
            index,
            len(name),
            None,
            ctypes.byref(size),
            ctypes.byref(kind),
            name,
        )
        if name.value != b"u0":
            continue
        if size.value != 1 or kind.value != _SAMPLER_2D:
            return False
        location = gl("glGetUniformLocation", _I, _U, ctypes.c_char_p)(
            program, name.value
        )
        if location < 0:
            return False
        actual = _I(-1)
        gl("glGetUniformiv", None, _U, _I, _PTR)(
            program, location, ctypes.byref(actual)
        )
        return actual.value == unit
    return False


def bind(driver, stack, program, output):
    """Bind a mipmapped texture to the reflected slot. Restore the active unit on exit."""
    from . import gles_draw

    unit = 0 if output else 8
    if not _bound(driver, program, unit):
        raise RuntimeError("the linked sampler type or unit changed")
    gl = driver._gl
    get = gl("glGetIntegerv", None, _U, _PTR)
    active = gl("glActiveTexture", None, _U)
    previous = _I()
    get(_ACTIVE_TEXTURE, ctypes.byref(previous))
    stack.callback(active, previous.value)
    active(_TEXTURE0 + unit)
    # Require unused texture, sampler and unpack-buffer bindings and a
    # tightly packed upload with no row stride or pixel skips.
    state = _I()
    for key in (0x8069, 0x8919, 0x88EF, 0x0CF2, 0x0CF3, 0x0CF4):
        get(key, ctypes.byref(state))
        if state.value:
            raise RuntimeError(
                "fragment sampler requires idle texture and unpack state"
            )
    gl("glBindTexture", None, _U, _U)(_TEXTURE_2D, gles_draw.new(gl, stack, "Textures"))
    gl("glTexStorage2D", None, _U, _I, _U, _I, _I)(_TEXTURE_2D, 5, _RGBA32F, 16, 16)
    parameter = gl("glTexParameteri", None, _U, _U, _I)
    parameter(_TEXTURE_2D, 0x2801, 0x2700)  # nearest texel, nearest mip
    parameter(_TEXTURE_2D, 0x2800, 0x2600)  # nearest magnification
    # New textures default to repeat along both axes.


def upload(driver, frame):
    import numpy as np

    put = driver._gl("glTexSubImage2D", None, _U, _I, _I, _I, _I, _I, _U, _U, _PTR)
    for level in range(5):
        side = 16 >> level
        values = np.arange(1, 1 + side * side * 4, dtype=np.float32) + np.float32(
            frame * 8192 + level * 1024
        )
        put(_TEXTURE_2D, level, 0, 0, side, side, _RGBA, _FLOAT, values.ctypes.data)


def expected(name, frame):
    """The 16x16 image spans four pixels, or eight after homogeneous division."""
    import numpy as np

    level = 1 if "Proj" in name else 2
    side = 16 >> level
    y, x = np.mgrid[:4, :4]
    if name.endswith("Offset"):
        x, y = (x + 1) % side, (y - 1) % side
    first = frame * 8192 + level * 1024 + 4 * (y * side + x) + 1
    return first[..., None] + np.arange(4)
