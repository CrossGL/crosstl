"""Read deterministic GLSL ES fragment rows on the linker's actual ES context."""

import ctypes
import re
from contextlib import ExitStack

from .model import Param, Signature, Type

_U, _I, _F = ctypes.c_uint, ctypes.c_int, ctypes.c_float
_PTR = ctypes.c_void_p
_RENDER = 0x8D41
_FRAMEBUFFER, _RGBA32F, _COMPLETE = 0x8D40, 0x8814, 0x8CD5
_COLOR0, _COLOR = 0x8CE0, 0x1800
_RGBA, _FLOAT = 0x1908, 0x1406
_SIDE = 6
_CLEAR = (-8.0, -7.0, -6.0, -5.0)


_VERTEX_SHADER, _FRAGMENT_SHADER = 0x8B31, 0x8B30
_COMPILE_STATUS, _LINK_STATUS = 0x8B81, 0x8B82
_TRIANGLES = 4
# Blending, depth, scissor, culling, rasterizer discard, stencil,
# sample coverage and alpha-to-coverage would invalidate the pixel oracle.
_DISABLED = (0x0BE2, 0x0B71, 0x0C11, 0x0B44, 0x8C89, 0x0B90, 0x80A0, 0x809E)


def _vertex(version, flat):
    """One oversized triangle. Swapping the axes reverses the winding and the provoking UV."""

    qualifier = "layout(location = 0) " if version == "#version 320 es" else ""
    if flat:
        qualifier += "flat "
    return f"""{version}
precision highp float;
uniform bool reverse;
{qualifier}out vec2 uv;
void main() {{
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    uv = reverse ? p.yx : p;
    gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
}}
"""


def _save(driver, stack):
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
            0x88ED,
            0x0D02,
            0x0D03,
            0x0D04,  # pixel pack buffer, row length and skips
        )
    ):
        raise RuntimeError(
            "fragment readback requires idle draw and pixel pack bindings"
        )
    if (
        any(gl("glIsEnabled", ctypes.c_ubyte, _U)(flag) for flag in _DISABLED)
        or tuple(values(0x0C23, 4)) != (1, 1, 1, 1)
        or values(0x0B46)[0] != 0x0901
    ):
        raise RuntimeError(
            "fragment readback requires the link worker's default raster state"
        )
    stack.callback(gl("glUseProgram", None, _U), 0)
    viewport = gl("glViewport", None, _I, _I, _I, _I)
    stack.callback(viewport, *values(0x0BA2, 4))
    viewport(1, 1, 4, 4)


def _program(driver, stack, fragment, flat):
    vertex = _vertex(fragment.splitlines()[0], flat)
    program = driver.glCreateProgram()
    stack.callback(driver.glDeleteProgram, program)
    for kind, text in ((_VERTEX_SHADER, vertex), (_FRAGMENT_SHADER, fragment)):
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
    driver.glLinkProgram(program)
    driver.glGetProgramiv(program, _LINK_STATUS, ctypes.byref(status))
    if not status.value:
        log = ctypes.create_string_buffer(512)
        driver.glGetProgramInfoLog(program, 512, None, log)
        raise RuntimeError(log.value.decode(errors="replace"))
    driver._gl("glUseProgram", None, _U)(program)
    loc = driver._gl("glGetUniformLocation", _I, _U, ctypes.c_char_p)(
        program, b"reverse"
    )
    if loc < 0:
        raise RuntimeError("missing reverse orientation uniform")
    output = driver._gl("glGetFragDataLocation", _I, _U, ctypes.c_char_p)
    for slot, name in _OUTPUT.findall(fragment):
        if output(program, name.encode()) != int(slot):
            raise RuntimeError(f"fragment output {name} inactive at location {slot}")
    return loc


def _targets(driver, stack, count):
    gl = driver._gl

    def new(kind):
        value = _U()
        gl("glGen" + kind, None, _I, _PTR)(1, ctypes.byref(value))
        stack.callback(gl("glDelete" + kind, None, _I, _PTR), 1, ctypes.byref(value))
        return value.value

    # Deleting these objects releases the temporary bindings.
    gl("glBindVertexArray", None, _U)(new("VertexArrays"))
    gl("glBindFramebuffer", None, _U, _U)(_FRAMEBUFFER, new("Framebuffers"))
    locations = (_U * count)(*range(_COLOR0, _COLOR0 + count))
    for location in locations:
        image = new("Renderbuffers")
        gl("glBindRenderbuffer", None, _U, _U)(_RENDER, image)
        gl("glRenderbufferStorage", None, _U, _U, _I, _I)(
            _RENDER, _RGBA32F, _SIDE, _SIDE
        )
        gl("glFramebufferRenderbuffer", None, _U, _U, _U, _U)(
            _FRAMEBUFFER, location, _RENDER, image
        )
    gl("glDrawBuffers", None, _I, _PTR)(count, locations)
    if gl("glCheckFramebufferStatus", _U, _U)(_FRAMEBUFFER) != _COMPLETE:
        raise RuntimeError("RGBA32F fragment framebuffer incomplete")
    return locations


def _read(driver, fragment, name):
    import numpy as np

    gl = driver._gl
    count = 2 if name == "multiple-render-targets" else 1
    result = np.full((2, count, _SIDE, _SIDE, 4), np.nan, dtype=np.float32)
    with ExitStack() as stack:
        _save(driver, stack)
        loc = _program(driver, stack, fragment, name == "flat-interpolation")
        locations = _targets(driver, stack, count)
        for reverse, frame in enumerate(result):
            for index in range(count):
                gl("glClearBufferfv", None, _U, _I, _PTR)(
                    _COLOR, index, (_F * 4)(*_CLEAR)
                )
            gl("glUniform1i", None, _I, _I)(loc, reverse)
            gl("glDrawArrays", None, _U, _I, _I)(_TRIANGLES, 0, 3)
            for location, image in zip(locations, frame):
                gl("glReadBuffer", None, _U)(location)
                gl("glReadPixels", None, _I, _I, _I, _I, _U, _U, _PTR)(
                    0, 0, _SIDE, _SIDE, _RGBA, _FLOAT, image.ctypes.data
                )
            if error := gl("glGetError", _U)():
                raise RuntimeError(hex(error))
    if error := gl("glGetError", _U)():
        raise RuntimeError(f"fragment cleanup failed with GL error {error:#x}")
    return result


def _expected(name):
    """A 4x4 viewport starts at (1, 1). Pixels outside it and discarded samples stay untouched."""

    import numpy as np

    y, x = np.mgrid[:4, :4].astype(np.float32) + 0.5
    u, v = x / 4, y / 4
    count = 2 if name == "multiple-render-targets" else 1
    result = np.full((2, count, _SIDE, _SIDE, 4), _CLEAR, np.float32)
    for reverse, frame in enumerate(result):
        pixels = frame[0, 1:-1, 1:-1]
        pixels[..., 0] = u
        pixels[..., 1] = v
        pixels[..., 2:] = (0, 1)
        if name in DERIVATIVES:
            pixels[..., :3] = DERIVATIVES[name]
            pixels[..., 3] = u * 0.5 + v
        if name == "discard":
            pixels[u < 0.5] = _CLEAR
        if name == "fragment-coordinate":
            pixels[..., 0] += (x + 1) * 0.5
            pixels[..., 1] += (y + 1) * 0.5
            pixels[..., 2] = 0.5
        if name == "flat-interpolation":
            pixels[..., :2] = (2, 0) if reverse else (0, 2)
        if name == "multiple-render-targets" or (name == "front-facing" and reverse):
            colors = frame[-1, 1:-1, 1:-1]
            colors[..., 0] = v
            colors[..., 1] = u
            colors[..., 2:] = (1, 1)
    return result


# The three input planes change by these exact amounts per pixel in the 4x4 viewport.
_DX, _DY = (1.0, -2.0, 0.5), (-0.5, 1.0, 3.5)
DERIVATIVES = {
    "dFdx": _DX,
    "dFdy": _DY,
    "fwidth": tuple(abs(x) + abs(y) for x, y in zip(_DX, _DY)),
}
_VEC3 = Type("float", (3,))


def derivative(feature):
    return (
        feature.language == "gles"
        and feature.name in DERIVATIVES
        and feature.name == feature.crossgl
        and feature.category == "function"
        and feature.stage == "fragment"
        and feature.signature == Signature(_VEC3, (Param(_VEC3),))
        and not (
            feature.spelling
            or feature.target
            or feature.extension
            or feature.counterpart
        )
    )


def derivative_source(name, dialect):
    """Use smooth pixel gradients in every lane and a separate output per fragment."""
    uv = dialect.stage_input("uv")
    return dialect.fragment(
        [],
        [
            f"vec3 a0 = vec3(4.0, -8.0, 2.0) * {uv}.x + vec3(-2.0, 4.0, 14.0) * {uv}.y;",
            f"vec3 r = {name}(a0);",
        ],
        inputs=[("vec2", "uv")],
        fragment_color=f"vec4(r, {uv}.x * 0.5 + {uv}.y)",
    )


NATIVE_MISMATCH = "native fragment pixels differ from the expected framebuffer"
PROBES = {
    **dict.fromkeys(DERIVATIVES, "function"),
    "fragment": "stage",
    "discard": "control-flow",
    "fragment-coordinate": "graphics",
    "front-facing": "graphics",
    "flat-interpolation": "graphics",
    "multiple-render-targets": "graphics",
}
_OUTPUT = re.compile(r"layout\(location = (\d+)\) out vec4 (\w+);")
_INPUT = re.compile(
    r"(?:layout\(location = 0\)|CROSSGL_LOCATION\(0\)) (flat )?in vec2 uv;"
)
_EXTRA = re.compile(
    r"\b(?:uniform|buffer|inout|shared|atomic\w*|sampler\w*|image\w*|gl_FragDepth|gl_SampleMask|for|while|do)\b"
)


def _shape(text, name):
    if _EXTRA.search(text) or _INPUT.findall(text) != (
        ["flat "] if name == "flat-interpolation" else [""]
    ):
        return False
    if len(re.findall(r"\bin\b", text)) != 1:
        return False
    count = 2 if name == "multiple-render-targets" else 1
    return (
        text.splitlines()[0] in {"#version 300 es", "#version 320 es"}
        and len(re.findall(r"\bout\b", text)) == count
        and sorted(int(number) for number, _ in _OUTPUT.findall(text))
        == list(range(count))
    )


def accepts(result):
    f = result.feature
    return (
        not result.into
        and result.direction in ("input", "output")
        and f.language == "gles"
        and f.stage == "fragment"
        and PROBES.get(f.name) == f.category
        and (
            derivative(f)
            if f.name in DERIVATIVES
            else not (f.signature or f.counterpart or f.target or f.extension)
        )
        and _shape(result.sources[0], f.name)
    )


def compare(sources, name, driver):
    """Require exact native and translated pixels in both windings, including each border."""
    from . import execution

    try:
        import numpy as np
    except ImportError as error:
        return {"unrun": str(error)}
    if driver is None:
        return {"unrun": "missing ES fragment context"}
    if name not in PROBES or not all(_shape(t, name) for t in sources):
        return {"unrun": "the translation needs a different fragment interface"}
    target = _expected(name)
    bits = target.view(np.uint32)
    role = "its native probe"
    try:
        native = _read(driver, sources[0], name)
        if not np.array_equal(native.view(np.uint32), bits):
            return {"unrun": NATIVE_MISMATCH}
        role = "the translation"
        actual = _read(driver, sources[1], name)
    except (RuntimeError, ValueError) as error:
        return {"unrun": f"{role} did not run (harness-error)\n{str(error)[:400]}"}
    if np.array_equal(actual.view(np.uint32), bits):
        return {"matched": True}
    winding, slot, y, x, c = np.argwhere(actual.view(np.uint32) != bits)[0]
    index = (winding, slot, y, x, c)
    return {
        "wrong": (
            f"{execution.DIVERGED}\nDraw {winding}, attachment {slot}, pixel ({x}, {y}), channel {c} is {actual[index]}, expected {target[index]}."
        )
    }
