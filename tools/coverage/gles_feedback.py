"""Capture GLSL ES vertex results before clipping on the link worker's real context."""

import ctypes
import re
import struct
from contextlib import ExitStack

from . import gles_draw

PROBES = {
    "vertex": "stage",
    "vertex-index": "graphics",
    "instance-index": "graphics",
    "point-size": "graphics",
    "clip-distance": "graphics",
    "cull-distance": "graphics",
}
NATIVE_MISMATCH = "native vertex feedback differs from the expected values"
_EXTRA = {
    "point-size": "gl_PointSize",
    "clip-distance": "gl_ClipDistance[0]",
    "cull-distance": "gl_CullDistance[0]",
}
_POSITIONS = (
    (-0.25, 0.5, -0.75, 1.0),
    (0.25, -0.125, 0.375, 0.5),
    (0.625, -0.625, 0.125, 2.0),
)
_INSTANCES = 2
_GUARD = -99.0
_U, _I, _PTR, _SIZE = ctypes.c_uint, ctypes.c_int, ctypes.c_void_p, ctypes.c_ssize_t
_FEEDBACK, _BUFFER, _DISCARD = 0x8E22, 0x8C8E, 0x8C89
_ARRAY, _POINTS = 0x8892, 0


def _shape(text, name):
    if (
        "layout(location = 0) in vec4 position;" not in text
        or len(re.findall(r"\bin\b", text)) != 1
        or text.splitlines()[0] not in {"#version 300 es", "#version 320 es"}
        or re.search(
            r"\b(?:uniform|buffer|inout|shared|atomic\w*|sampler\w*|image\w*|for|while|do)\b",
            text,
        )
    ):
        return False
    if "gl_Position =" not in text:
        return False
    if extra := _EXTRA.get(name):
        return f"{extra} =" in text
    return True


def accepts(result):
    feature = result.feature
    return (
        not result.into
        and result.direction in ("input", "output")
        and feature.language == "gles"
        and feature.stage == "vertex"
        and PROBES.get(feature.name) == feature.category
        and not (
            feature.signature
            or feature.counterpart
            or feature.target
            or feature.extension
        )
        and _shape(result.sources[0], feature.name)
    )


def _expected(name):
    """Two instances of three vertices and four untouched words beyond the last output."""
    for instance in range(_INSTANCES):
        for vertex, (x, y, z, w) in enumerate(_POSITIONS):
            offset = {"vertex-index": vertex, "instance-index": instance}.get(name, 0)
            yield from (2 * x + offset, 2 * y, 2 * z, 2 * w)
            if name in _EXTRA:
                yield 2 if name == "point-size" else x
    yield from (_GUARD,) * 4


def _read(driver, vertex, name, count):
    gl = driver._gl
    varyings = [b"gl_Position"]
    if extra := _EXTRA.get(name):
        varyings.append(extra.encode())
    version = vertex.splitlines()[0]
    fragment = f"""{version}
precision highp float;
layout(location = 0) out vec4 color;
void main() {{ color = vec4(1.0); }}
"""
    with ExitStack() as stack:
        gles_draw.prepare(driver, stack)
        program = gles_draw.program(driver, stack, vertex, fragment, feedback=varyings)
        if (
            gl("glGetAttribLocation", _I, _U, ctypes.c_char_p)(program, b"position")
            != 0
        ):
            raise RuntimeError("expected position at attribute 0")
        gles_draw.targets(driver, stack, 1)
        gl("glBindTransformFeedback", None, _U, _U)(
            _FEEDBACK, gles_draw.new(gl, stack, "TransformFeedbacks")
        )

        def buffer(target, values):
            data = (ctypes.c_float * len(values))(*values)
            handle = gles_draw.new(gl, stack, "Buffers")
            gl("glBindBuffer", None, _U, _U)(target, handle)
            gl("glBufferData", None, _U, _SIZE, _PTR, _U)(
                target, ctypes.sizeof(data), data, 0x88E8
            )
            return handle

        buffer(_ARRAY, [x for p in _POSITIONS for x in p])
        gl("glEnableVertexAttribArray", None, _U)(0)
        gl("glVertexAttribPointer", None, _U, _I, _U, ctypes.c_ubyte, _I, _PTR)(
            0, 4, 0x1406, 0, 0, None
        )
        output = buffer(_BUFFER, [_GUARD] * count)
        gl("glBindBufferBase", None, _U, _U, _U)(_BUFFER, 0, output)
        gl("glEnable", None, _U)(_DISCARD)
        stack.callback(gl("glDisable", None, _U), _DISCARD)
        begin = gl("glBeginTransformFeedback", None, _U)
        draw = gl("glDrawArraysInstanced", None, _U, _I, _I, _I)
        end = gl("glEndTransformFeedback", None)
        begin(_POINTS)
        try:
            draw(_POINTS, 0, len(_POSITIONS), _INSTANCES)
        finally:
            end()
        if error := gl("glGetError", _U)():
            raise RuntimeError(f"vertex feedback failed with GL error {error:#x}")
        size = count * ctypes.sizeof(ctypes.c_float)
        unmap = gl("glUnmapBuffer", ctypes.c_ubyte, _U)
        mapped = gl("glMapBufferRange", _PTR, _U, _SIZE, _SIZE, _U)(_BUFFER, 0, size, 1)
        if not mapped:
            raise RuntimeError("could not map the feedback buffer")
        try:
            data = ctypes.string_at(mapped, size)
        finally:
            valid = unmap(_BUFFER)
        if not valid:
            raise RuntimeError("the feedback buffer contents became invalid")
    if error := gl("glGetError", _U)():
        raise RuntimeError(f"vertex cleanup failed with GL error {error:#x}")
    return data


def compare(sources, name, driver):
    from . import execution

    if (
        driver is None
        or len(sources) != 2
        or name not in PROBES
        or not all(_shape(t, name) for t in sources)
    ):
        return {
            "unrun": "vertex feedback requires the ES context and position interface"
        }
    values = tuple(_expected(name))
    expected = struct.pack(f"={len(values)}f", *values)
    for index, text in enumerate(sources):
        role = "the translation" if index else "its native probe"
        try:
            actual = _read(driver, text, name, len(values))
        except (RuntimeError, ValueError) as error:
            return {"unrun": f"{role} did not run (harness-error)\n{str(error)[:400]}"}
        if not isinstance(actual, bytes) or len(actual) != len(expected):
            return {"unrun": f"{role} returned incomplete vertex feedback"}
        if actual == expected:
            continue
        if not index:
            return {"unrun": NATIVE_MISMATCH}
        word = next(i for i, (a, b) in enumerate(zip(actual, expected)) if a != b) // 4
        result = struct.unpack_from("=f", actual, word * 4)[0]
        return {
            "wrong": (
                f"{execution.DIVERGED}\nVertex feedback word {word} is {result}, expected {values[word]}."
            )
        }
    return {"matched": True}
