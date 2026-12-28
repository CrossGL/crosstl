"""The GLSL ES geometry layouts and exact per-primitive transform feedback oracle."""

import ctypes
import re
from typing import NamedTuple

_POINTS, _LINES, _LINE_STRIP, _TRIANGLES, _TRIANGLE_STRIP = 0, 1, 3, 4, 5
_LINES_ADJACENCY, _TRIANGLES_ADJACENCY = 10, 12


class Layout(NamedTuple):
    mode: int
    width: int
    selected: tuple[int, ...] = (0,)
    topology: int = _POINTS
    vertices: int = 1
    invocations: int = 1


_LAYOUTS = {
    "geometry": Layout(_POINTS, 1),
    "geometry-input-lines": Layout(_LINES, 2, (0, 1)),
    "geometry-input-triangles": Layout(_TRIANGLES, 3, (0, 1, 2)),
    "geometry-input-lines-adjacency": Layout(_LINES_ADJACENCY, 4, (1, 2, 3)),
    "geometry-input-triangles-adjacency": Layout(_TRIANGLES_ADJACENCY, 6, (0, 2, 5)),
    "geometry-output-line-strip": Layout(_POINTS, 1, topology=_LINE_STRIP, vertices=2),
    "geometry-output-triangle-strip": Layout(
        _POINTS, 1, topology=_TRIANGLE_STRIP, vertices=3
    ),
    "geometry-invocations": Layout(_POINTS, 1, invocations=2),
}
PROBES = {name: "stage" if name == "geometry" else "graphics" for name in _LAYOUTS}
NATIVE_MISMATCH = "native geometry feedback differs from the expected values"
VERTEX = """#version 320 es
precision highp float;
layout(location = 0) in vec4 data;
layout(location = 0) out vec4 position;
void main() {
    position = data;
    gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
}
"""
_INPUT = re.compile(r"layout\(location = 0\) in vec4 \w+\[(\d*)\];")


def shape(text, name):
    # Each stage has one input topology declaration and one varying array.
    return (
        text.startswith("#version 320 es\n")
        and len(re.findall(r"\bin\b", text)) == 2
        and len(re.findall(r"\bout\b", text)) == 1
        and _INPUT.findall(text) in ([""], [str(_LAYOUTS[name].width)])
    )


def positions(name):
    """Two primitives with opposite signs. The first component distinguishes each input subset."""
    return [
        (sign * 2.0 ** (-i - 1), sign * (i - 1.5), sign * ((i + 1) / 8), 1.0)
        for sign in (1, -1)
        for i in range(_LAYOUTS[name].width)
    ]


def expected(name):
    layout = _LAYOUTS[name]
    data = positions(name)
    for base in (0, layout.width):
        for invocation in range(layout.invocations):
            for vertex in range(layout.vertices):
                scale = 2 if name == "geometry" else (invocation + 1) * (vertex + 1)
                for lane in range(4):
                    yield sum(data[base + i][lane] for i in layout.selected) * scale


def modes(driver, program, name):
    """Check the linked geometry stage before sizing and starting feedback."""
    layout = _LAYOUTS[name]
    # GL_GEOMETRY_INPUT_TYPE, OUTPUT_TYPE, VERTICES_OUT and SHADER_INVOCATIONS.
    for key, value in (
        (0x8917, layout.mode),
        (0x8918, layout.topology),
        (0x8916, layout.vertices),
        (0x887F, layout.invocations),
    ):
        actual = ctypes.c_int(-1)
        driver.glGetProgramiv(program, key, ctypes.byref(actual))
        if actual.value != value:
            raise RuntimeError("geometry layout differs from the expected draw")
    # Transform feedback takes the primitive class, not the strip topology.
    capture = {_POINTS: _POINTS, _LINE_STRIP: _LINES, _TRIANGLE_STRIP: _TRIANGLES}
    return layout.mode, capture[layout.topology]
