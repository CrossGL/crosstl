"""Shared OpenGL ES program, framebuffer and state handling for the link worker's draws."""

import ctypes

_U, _I, _PTR = ctypes.c_uint, ctypes.c_int, ctypes.c_void_p
_RENDER = 0x8D41
_FRAMEBUFFER, _RGBA32F, _COMPLETE = 0x8D40, 0x8814, 0x8CD5
_COLOR0 = 0x8CE0
SIDE = 6
_VERTEX_SHADER, _FRAGMENT_SHADER, _GEOMETRY_SHADER = 0x8B31, 0x8B30, 0x8DD9
_TESS_CONTROL_SHADER, _TESS_EVALUATION_SHADER = 0x8E88, 0x8E87
_COMPILE_STATUS, _LINK_STATUS = 0x8B81, 0x8B82
# Blending, depth, scissor, culling, rasterizer discard, stencil,
# sample coverage and alpha-to-coverage would invalidate the pixel oracle.
_DISABLED = (0x0BE2, 0x0B71, 0x0C11, 0x0B44, 0x8C89, 0x0B90, 0x80A0, 0x809E)


def prepare(driver, stack):
    """Require an idle link context and restore the viewport and program after the draw."""
    gl = driver._gl
    get = gl("glGetIntegerv", None, _U, _PTR)

    def values(key, n=1):
        results = (_I * n)()
        get(key, results)
        return results

    # Every draw precedes the first compute dispatch on a new link worker.
    # Keep inactive framebuffer, VAO and program bindings empty. In particular
    # a program marked for deletion cannot be restored once it is unbound.
    if any(
        values(key)[0]
        for key in (
            0x8CA6,
            0x8CAA,
            0x8CA7,  # draw and read framebuffers, renderbuffer
            0x85B5,
            0x8B8D,  # vertex array and program
            0x8894,  # array buffer
            0x8E25,
            0x8E24,
            0x8C8F,  # transform feedback object, activity and buffer
            0x88ED,
            0x0D02,
            0x0D03,
            0x0D04,  # pixel pack buffer, row length and skips
        )
    ):
        raise RuntimeError(
            "graphics readback requires idle draw and pixel pack bindings"
        )
    if (
        any(gl("glIsEnabled", ctypes.c_ubyte, _U)(flag) for flag in _DISABLED)
        or tuple(values(0x0C23, 4)) != (1, 1, 1, 1)
        or values(0x0B46)[0] != 0x0901
    ):
        raise RuntimeError(
            "graphics readback requires the link worker's default raster state"
        )
    stack.callback(gl("glUseProgram", None, _U), 0)
    viewport = gl("glViewport", None, _I, _I, _I, _I)
    stack.callback(viewport, *values(0x0BA2, 4))
    viewport(1, 1, 4, 4)


def program(
    driver, stack, vertex, fragment, *, feedback=(), geometry=None, tessellation=None
):
    """Register any requested transform feedback and link the draw stages."""
    program = driver.glCreateProgram()
    stack.callback(driver.glDeleteProgram, program)
    stages = [(_VERTEX_SHADER, vertex), (_FRAGMENT_SHADER, fragment)]
    if tessellation is not None:
        control, evaluation = tessellation
        stages.extend(
            [(_TESS_CONTROL_SHADER, control), (_TESS_EVALUATION_SHADER, evaluation)]
        )
    if geometry is not None:
        stages.append((_GEOMETRY_SHADER, geometry))
    for kind, text in stages:
        shader = driver.glCreateShader(kind)
        stack.callback(driver.glDeleteShader, shader)
        source = ctypes.c_char_p(text.encode())
        driver.glShaderSource(shader, 1, ctypes.byref(source), None)
        driver.glCompileShader(shader)
        status = _I()
        driver.glGetShaderiv(shader, _COMPILE_STATUS, ctypes.byref(status))
        if not status.value:
            log = ctypes.create_string_buffer(512)
            driver.glGetShaderInfoLog(shader, 512, None, log)
            raise RuntimeError(log.value.decode(errors="replace"))
        driver.glAttachShader(program, shader)
    if feedback:
        names = (ctypes.c_char_p * len(feedback))(*feedback)
        driver._gl("glTransformFeedbackVaryings", None, _U, _I, _PTR, _U)(
            program, len(names), names, 0x8C8C  # GL_INTERLEAVED_ATTRIBS
        )
    driver.glLinkProgram(program)
    driver.glGetProgramiv(program, _LINK_STATUS, ctypes.byref(status))
    if not status.value:
        log = ctypes.create_string_buffer(512)
        driver.glGetProgramInfoLog(program, 512, None, log)
        raise RuntimeError(log.value.decode(errors="replace"))
    driver._gl("glUseProgram", None, _U)(program)
    return program


def new(gl, stack, kind):
    """Delete each temporary GL object on leaving this draw, including error paths."""
    value = _U()
    gl("glGen" + kind, None, _I, _PTR)(1, ctypes.byref(value))
    stack.callback(gl("glDelete" + kind, None, _I, _PTR), 1, ctypes.byref(value))
    return value.value


def targets(driver, stack, count):
    gl = driver._gl
    # Deleting these objects releases the temporary bindings.
    gl("glBindVertexArray", None, _U)(new(gl, stack, "VertexArrays"))
    gl("glBindFramebuffer", None, _U, _U)(_FRAMEBUFFER, new(gl, stack, "Framebuffers"))
    locations = (_U * count)(*range(_COLOR0, _COLOR0 + count))
    for location in locations:
        image = new(gl, stack, "Renderbuffers")
        gl("glBindRenderbuffer", None, _U, _U)(_RENDER, image)
        gl("glRenderbufferStorage", None, _U, _U, _I, _I)(_RENDER, _RGBA32F, SIDE, SIDE)
        gl("glFramebufferRenderbuffer", None, _U, _U, _U, _U)(
            _FRAMEBUFFER, location, _RENDER, image
        )
    gl("glDrawBuffers", None, _I, _PTR)(count, locations)
    if gl("glCheckFramebufferStatus", _U, _U)(_FRAMEBUFFER) != _COMPLETE:
        raise RuntimeError("RGBA32F fragment framebuffer incomplete")
    return locations


def depth_columns(driver, stack, *, writable=False):
    """Prime a binary32 depth image with the exact fragment depth expected at each column."""
    gl = driver._gl
    get = gl("glGetIntegerv", None, _U, _PTR)
    mask, previous, box = _I(), _I(), (_I * 4)()
    get(0x0B72, ctypes.byref(mask))
    if not mask.value:
        raise RuntimeError("fragment depth requires an enabled depth write mask")
    get(0x0B74, ctypes.byref(previous))
    get(0x0C10, box)
    scissor = gl("glScissor", None, _I, _I, _I, _I)
    stack.callback(gl("glDepthFunc", None, _U), previous.value)
    stack.callback(scissor, *box)
    image = new(gl, stack, "Renderbuffers")
    gl("glBindRenderbuffer", None, _U, _U)(_RENDER, image)
    gl("glRenderbufferStorage", None, _U, _U, _I, _I)(_RENDER, 0x8CAC, SIDE, SIDE)
    gl("glFramebufferRenderbuffer", None, _U, _U, _U, _U)(
        _FRAMEBUFFER, 0x8D00, _RENDER, image
    )
    if gl("glCheckFramebufferStatus", _U, _U)(_FRAMEBUFFER) != _COMPLETE:
        raise RuntimeError("DEPTH_COMPONENT32F framebuffer incomplete")

    # prepare() verified that scissoring and depth testing were disabled.
    enable, disable = gl("glEnable", None, _U), gl("glDisable", None, _U)
    enable(0x0C11)
    try:
        for column in range(4):
            scissor(column + 1, 0, 1, SIDE)
            depth = ctypes.c_float((column + 0.5) / 8 + 0.25)
            gl("glClearBufferfv", None, _U, _I, _PTR)(0x1801, 0, ctypes.byref(depth))
    finally:
        disable(0x0C11)
    if not writable:
        # Keep the expected depth immutable across repeated comparisons.
        depth_mask = gl("glDepthMask", None, ctypes.c_ubyte)
        depth_mask(0)
        stack.callback(depth_mask, 1)
    enable(0x0B71)
    stack.callback(disable, 0x0B71)
