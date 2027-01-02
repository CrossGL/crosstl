"""Capture GLSL ES positions and extra outputs before clipping on the link worker's real context."""

import ctypes
import re
import struct
from contextlib import ExitStack

from . import gles_control, gles_draw, gles_geometry, gles_qualifiers, gles_tessellation

PROBES = {
    "vertex": "stage",
    "vertex-index": "graphics",
    "instance-index": "graphics",
    "point-size": "graphics",
    "invariant-position": "graphics",
    "clip-distance": "graphics",
    "cull-distance": "graphics",
}
NATIVE_MISMATCH = "native vertex feedback differs from the expected values"
STAGES = {
    "vertex": (PROBES, NATIVE_MISMATCH),
    "geometry": (gles_geometry.PROBES, gles_geometry.NATIVE_MISMATCH),
    "tessellation-control": (gles_control.PROBES, gles_control.NATIVE_MISMATCH),
    "tessellation-evaluation": (
        gles_tessellation.PROBES,
        gles_tessellation.NATIVE_MISMATCH,
    ),
}
_EXTRA = {
    "point-size": "gl_PointSize",
    "clip-distance": "gl_ClipDistance[0]",
    "cull-distance": "gl_CullDistance[0]",
}
_PASS_THROUGH_VERTEX = """#version 320 es
precision highp float;
layout(location = 0) in vec4 data;
layout(location = 0) out vec4 position;
void main() {
    position = data;
    gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
}
"""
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
    if re.search(
        r"\b(?:uniform|buffer|inout|shared|atomic\w*|sampler\w*|image\w*|for|while|do)\b",
        text,
    ):
        return False
    if name in gles_control.PROBES:
        return gles_control.shape(text, name)
    if "gl_Position =" not in text:
        return False
    if name in gles_tessellation.PROBES:
        return gles_tessellation.shape(text, name)
    if name in gles_geometry.PROBES:
        return gles_geometry.shape(text, name)
    if (
        "layout(location = 0) in vec4 position;" not in text
        or len(re.findall(r"\bin\b", text)) != 1
        or text.splitlines()[0] not in {"#version 300 es", "#version 320 es"}
    ):
        return False
    if extra := _EXTRA.get(name):
        return f"{extra} =" in text
    return True


def _feature(feature):
    if feature.stage == "tessellation-control":
        return gles_control.accepts(feature)
    if feature.category == "function":
        return gles_geometry.emission(feature)
    if feature.name == "invariant-position" and (feature.spelling or feature.crossgl):
        return False
    probes, _ = STAGES.get(feature.stage, ({}, None))
    return (
        feature.language == "gles"
        and feature.name in probes
        and probes[feature.name] == feature.category
        and not (
            feature.signature
            or feature.counterpart
            or feature.target
            or feature.extension
        )
    )


def accepts(result):
    return (
        not result.into
        and result.direction in ("input", "output")
        and _feature(result.feature)
        and _shape(result.sources[0], result.feature.name)
    )


def _vertices(name):
    """Two instances of three vertices."""
    for instance in range(_INSTANCES):
        for vertex, (x, y, z, w) in enumerate(_POSITIONS):
            offset = {"vertex-index": vertex, "instance-index": instance}.get(name, 0)
            yield from (2 * x + offset, 2 * y, 2 * z, 2 * w)
            if name in _EXTRA:
                yield 2 if name == "point-size" else x


def _expected(name, driver=None):
    if name in gles_tessellation.PROBES or name in gles_control.PROBES:
        layout = "tessellation-evaluation" if name in gles_control.PROBES else name

        def read(source, words):
            return _read(driver, source, layout, words)

        points = gles_tessellation.expected(layout, read, _GUARD)
        if name in gles_control.PROBES:
            yield from gles_control.expected(name, points, _GUARD)
        else:
            yield from points
    elif name in gles_geometry.PROBES:
        yield from gles_geometry.expected(name)
        if name == "EndPrimitive":
            # Two input points can each emit one unexpected connecting line.
            yield from (_GUARD,) * 16
    else:
        yield from _vertices(name)
    yield from (_GUARD,) * 4


def _read(
    driver,
    shader,
    name,
    count,
    *,
    positions=None,
    instances=_INSTANCES,
    patch=None,
    clockwise=False,
):
    gl = driver._gl
    geometry = shader if name in gles_geometry.PROBES else None
    tessellation = None
    width = None
    varyings = [b"gl_Position"]
    if name in gles_control.PROBES:
        if patch is None:
            positions = gles_control.positions(name)
            observer = gles_control.evaluation(name)
        else:
            observer, width = patch
        tessellation = (shader, observer)
        varyings.append(b"levels")
        if name == "tessellation-patch-output":
            varyings.append(b"patchValue")
    elif name in gles_tessellation.PROBES:
        if patch is None:
            positions = gles_tessellation.positions(name)
            control = gles_tessellation.control(name)
        else:
            control, width = patch
        tessellation = (control, shader)
    elif positions is None:
        positions = gles_geometry.positions(name) if geometry else _POSITIONS
    if patch is not None and (
        not positions or not width or width < 0 or len(positions) % width
    ):
        raise ValueError("expected complete input patches")
    vertex = shader if name in PROBES else _PASS_THROUGH_VERTEX
    attribute = b"position" if name in PROBES else b"data"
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
        program = gles_draw.program(
            driver,
            stack,
            vertex,
            fragment,
            feedback=varyings,
            geometry=geometry,
            tessellation=tessellation,
        )
        if gl("glGetAttribLocation", _I, _U, ctypes.c_char_p)(program, attribute) != 0:
            raise RuntimeError("expected position at attribute 0")
        if tessellation:
            layout = name
            if name in gles_control.PROBES:
                layout = (
                    "tessellation-winding-cw"
                    if clockwise
                    else "tessellation-evaluation"
                )
            mode, capture = gles_tessellation.modes(
                driver, stack, program, layout, input_width=width or len(positions)
            )
        elif geometry:
            mode, capture = gles_geometry.modes(driver, program, name)
        else:
            mode, capture = _POINTS, _POINTS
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

        buffer(_ARRAY, [x for p in positions for x in p])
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
        begin(capture)
        try:
            draw(mode, 0, len(positions), instances if name in PROBES else 1)
        finally:
            end()
        if error := gl("glGetError", _U)():
            raise RuntimeError(f"transform feedback failed with GL error {error:#x}")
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
        raise RuntimeError(
            f"transform feedback cleanup failed with GL error {error:#x}"
        )
    return data


def compare(sources, name, driver):
    from . import execution

    stage = next((key for key, (probes, _) in STAGES.items() if name in probes), None)

    if (
        driver is None
        or len(sources) != 2
        or not stage
        or not all(_shape(t, name) for t in sources)
    ):
        return {
            "unrun": f"{stage} feedback requires the ES context and position interface"
        }
    try:
        values = tuple(_expected(name, driver))
    except (RuntimeError, ValueError) as error:
        return {
            "unrun": (
                f"coordinate control did not run (harness-error)\n{str(error)[:400]}"
            )
        }
    expected = struct.pack(f"={len(values)}f", *values)
    for index, text in enumerate(sources):
        role = "the translation" if index else "its native probe"
        try:
            actual = _read(driver, text, name, len(values))
        except (RuntimeError, ValueError) as error:
            return {"unrun": f"{role} did not run (harness-error)\n{str(error)[:400]}"}
        if not isinstance(actual, bytes) or len(actual) != len(expected):
            return {"unrun": f"{role} returned incomplete {stage} feedback"}
        if issue := gles_qualifiers.check(text, name, native=not index):
            return issue
        if actual == expected:
            continue
        if not index:
            return {"unrun": STAGES[stage][1]}
        word = next(i for i, (a, b) in enumerate(zip(actual, expected)) if a != b) // 4
        result = struct.unpack_from("=f", actual, word * 4)[0]
        return {
            "wrong": (
                f"{execution.DIVERGED}\n{stage.title()} feedback word {word} is {result}, expected {values[word]}."
            )
        }
    return {"matched": True}
