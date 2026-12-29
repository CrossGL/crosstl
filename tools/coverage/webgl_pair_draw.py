"""Draw a translated WebGL probe on the EGL worker's actual GL or ES context."""

from __future__ import annotations

import ctypes as ct
import struct
from contextlib import ExitStack

from . import webgl_encoding

_I, _U, _P = ct.c_int, ct.c_uint, ct.c_void_p
_FLOAT, _VEC4 = 0x1406, 0x8B52
_FIELDS = {"fin": (_FLOAT, "f"), "iin": (0x1404, "i"), "uin": (0x1405, "I")}
_UNIFORM_OFFSET, _UNIFORM_ARRAY_STRIDE, _UNIFORM_BLOCK_INDEX = 0x8A3B, 0x8A3C, 0x8A3A
_ACTIVE_UNIFORMS, _ACTIVE_UNIFORM_BLOCKS = 0x8B86, 0x8A36
_FRAMEBUFFER, _RENDERBUFFER, _COLOR0 = 0x8D40, 0x8D41, 0x8CE0
_SENTINEL = (-8.0, -7.0, -6.0, -5.0)
_VERTEX = """
void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""


def _interface(driver, program, names):
    """Require one vec4 output and the exact std140 equivalent of the loose arrays."""
    gl = driver._gl
    count = _I()
    driver.glGetProgramiv(program.glo, _ACTIVE_UNIFORM_BLOCKS, ct.byref(count))
    if count.value != 1 or "Uniforms" not in program:
        return False
    block = program["Uniforms"]
    driver.glGetProgramiv(program.glo, _ACTIVE_UNIFORMS, ct.byref(count))
    n = len(names)
    if count.value != n or block.binding != 0 or block.size != 512 * n:
        return False
    uniform = gl("glGetActiveUniform", None, _U, _U, _I, _P, _P, _P, _P)
    indices = []
    expected = {f"{name}[0]": _FIELDS[name][0] for name in names}
    for i in range(n):
        name, size, kind = ct.create_string_buffer(64), _I(), _U()
        uniform(program.glo, i, len(name), None, ct.byref(size), ct.byref(kind), name)
        key = name.value.decode()
        if size.value != 32 or expected.pop(key, None) != kind.value:
            return False
        indices.append(names.index(key[:-3]))
    properties = gl("glGetActiveUniformsiv", None, _U, _I, _P, _U, _P)
    for prop, values in (
        (_UNIFORM_BLOCK_INDEX, [block.index] * n),
        (_UNIFORM_OFFSET, [512 * i for i in indices]),
        (_UNIFORM_ARRAY_STRIDE, [16] * n),
    ):
        actual = (_I * n)()
        properties(program.glo, n, (_U * n)(*range(n)), prop, actual)
        if list(actual) != values:
            return False

    # Both desktop GL 4.5 and ES 3.2 support program interface queries.
    output, active_resources = 0x92E4, 0x92F5
    gl("glGetProgramInterfaceiv", None, _U, _U, _U, _P)(
        program.glo, output, active_resources, ct.byref(count)
    )
    if count.value != 1:
        return False
    props = (_U * 3)(0x92FA, 0x92FB, 0x930E)  # TYPE, ARRAY_SIZE, LOCATION
    actual = (_I * 3)()
    gl("glGetProgramResourceiv", None, _U, _U, _U, _I, _P, _I, _P, _P)(
        program.glo, output, 0, 3, props, 3, None, actual
    )
    return list(actual) == [_VEC4, 1, 0]


def _uniforms(names, samples, k, feature):
    """Match webgl.mjs uniformRows, including sentinels after each argument."""
    data = bytearray(512 * len(names))
    for i, name in enumerate(names):
        row = samples[name][k] if samples else None
        fmt = "I" if feature in webgl_encoding.WORD_INPUTS else _FIELDS[name][1]
        for j in range(32):
            sample = (k + 1 + j % 15) % 16 if j else k
            value = sample if name == "iin" else (5 * sample % 16) * 0.5 - 3.75
            if row is not None:
                value = row[j] if j < len(row) else 8 + sample
            struct.pack_into(fmt, data, 512 * i + 16 * j, value)
    return data


def _framebuffer(gl, color, stack):
    # Explicitly select the color attachment for both APIs. Desktop GL's
    # glDrawBuffer and glClearDepth are not available on ES.
    fb = _U()
    gl("glGenFramebuffers", None, _I, _P)(1, ct.byref(fb))
    stack.callback(gl("glDeleteFramebuffers", None, _I, _P), 1, ct.byref(fb))
    gl("glBindFramebuffer", None, _U, _U)(_FRAMEBUFFER, fb.value)
    gl("glFramebufferRenderbuffer", None, _U, _U, _U, _U)(
        _FRAMEBUFFER, _COLOR0, _RENDERBUFFER, color.glo
    )
    gl("glDrawBuffers", None, _I, _P)(1, ct.byref(_U(_COLOR0)))
    gl("glReadBuffer", None, _U)(_COLOR0)
    if gl("glCheckFramebufferStatus", _U, _U)(_FRAMEBUFFER) != 0x8CD5:
        raise RuntimeError("incomplete RGBA32F framebuffer")
    gl("glClearBufferfv", None, _U, _I, _P)(0x1800, 0, (ct.c_float * 4)(*_SENTINEL))


def _render(driver, context, source, names, samples, feature):
    with ExitStack() as stack:

        def own(resource):
            stack.callback(resource.release)
            return resource

        program = own(
            context.program(
                vertex_shader=source.splitlines()[0] + _VERTEX, fragment_shader=source
            )
        )
        if not _interface(driver, program, names):
            return {
                "rebound": (
                    "expected the std140 Uniforms block and one vec4 at location 0"
                )
            }
        vao = own(context.vertex_array(program, []))
        color = own(context.renderbuffer((18, 3), components=4, dtype="f4"))
        _framebuffer(driver._gl, color, stack)
        buffer = own(context.buffer(reserve=512 * len(names)))
        buffer.bind_to_uniform_block(0)
        for k in range(16):
            buffer.write(_uniforms(names, samples, k, feature))
            context.viewport = (k + 1, 1, 1, 1)
            vao.render(vertices=3)
        pixels = (ct.c_float * (18 * 3 * 4))()
        driver._gl("glReadPixels", None, _I, _I, _I, _I, _U, _U, _P)(
            0, 0, 18, 3, 0x1908, _FLOAT, pixels
        )
        # Each one-pixel viewport lies inside a ring of untouched pixels.
        before, after = 19 * 4, 35 * 4
        if pixels[:before] + pixels[after:] != list(_SENTINEL) * 38:
            return {"unrun": "unexpected framebuffer guard pixels"}
        if feature in webgl_encoding.WORD_OUTPUTS:
            # Read the same bits as Chromium's Uint32Array view of the attachment.
            pixels = (ct.c_uint32 * len(pixels)).from_buffer(pixels)
        return {"values": pixels[before:after]}


def _version(es, feature):
    if es:
        return "#version 300 es\n"
    if feature in {
        "packHalf2x16",
        "unpackHalf2x16",
        "packSnorm2x16",
        "unpackSnorm2x16",
    }:
        return "#version 420 core\n"
    if feature in {"packUnorm2x16", "unpackUnorm2x16"}:
        return "#version 400 core\n"
    return "#version 330 core\n"


def draw(driver, api, identity, job):
    """Use the isolated EGL worker and its exact compiler profile."""
    from . import linking

    if identity != f"{api}-llvmpipe":
        return {"unrun": "no llvmpipe context"}
    source = job["webgl_pair"]
    version = (driver.glGetString(linking._GL_VERSION) or b"").decode()
    es = api == "opengles"
    if not version or version.startswith("OpenGL ES") != es:
        return {"unrun": "unexpected GL context"}
    if not source.startswith(_version(es, job["feature"])):
        return {"unrun": "unexpected translated fragment version"}
    checked = driver.link(linking.SHADER_TYPES["fragment"], source)
    if checked["status"] != "linked":
        return {"rejected": linking._said(checked), "version": version}
    try:
        import moderngl
    except ImportError:
        return {"unrun": "ModernGL is unavailable"}
    try:
        context = moderngl.get_context()
        result = _render(
            driver, context, source, job["names"], job["samples"], job["feature"]
        )
        if (error := context.error) != "GL_NO_ERROR":
            return {"unrun": error}
        return {**result, "version": version}
    except (OSError, RuntimeError, moderngl.Error) as error:
        return {"unrun": str(error)[:400]}
