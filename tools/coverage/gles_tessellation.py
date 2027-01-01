"""Exact transform feedback for the GLSL ES tessellation evaluation probes."""

import ctypes
import re
import struct
from typing import NamedTuple

_POINTS, _LINES, _TRIANGLES, _QUADS, _PATCHES = 0, 1, 4, 7, 14
_DOMAINS = {"triangles": (_TRIANGLES, 3), "quads": (_QUADS, 4), "isolines": (0x8E7A, 2)}
_SPACING = {
    "equal_spacing": 0x0202,
    "fractional_even_spacing": 0x8E7C,
    "fractional_odd_spacing": 0x8E7B,
}


class Layout(NamedTuple):
    vertices: int = 3
    domain: str = "triangles"
    spacing: str = "equal_spacing"
    winding: str = "ccw"
    points: bool = False


_LAYOUTS = {
    "tessellation-evaluation": Layout(),
    "tessellation-domain-quads": Layout(6, "quads"),
    "tessellation-domain-isolines": Layout(8, "isolines"),
    "tessellation-level-input": Layout(),
    "tessellation-patch-input": Layout(),
    "tessellation-point-mode": Layout(points=True),
    "tessellation-spacing-fractional-even": Layout(
        18, spacing="fractional_even_spacing"
    ),
    "tessellation-spacing-fractional-odd": Layout(spacing="fractional_odd_spacing"),
    "tessellation-winding-cw": Layout(winding="cw"),
}
PROBES = {
    name: "stage" if name == "tessellation-evaluation" else "graphics"
    for name in _LAYOUTS
}
NATIVE_MISMATCH = (
    "native tessellation evaluation feedback differs from the expected values"
)
# Disjoint lanes and power-of-two scales keep all products and sums exact.
CONTROL_POINTS = ((0.5, 0, 0, 2), (0, 0.25, 0, 0), (0, 0, 0.125, 0), (0, 0, 8, 0))


def shape(text, name):
    patch = name == "tessellation-patch-input"
    return (
        text.startswith("#version 320 es\n")
        and len(re.findall(r"\bin\b", text)) == 2 + patch
        and not re.search(r"\bout\b", text)
        and re.search(r"layout\(location = 0\) in vec4 \w+\[\];", text) is not None
        and (
            not patch
            or re.search(r"layout\(location = 1\) patch in vec4 \w+;", text) is not None
        )
    )


def positions(name):
    return CONTROL_POINTS[: _DOMAINS[_LAYOUTS[name].domain][1]]


def control(name, *, levels=None, paired_patch=False):
    """One invocation writes all patch constants. Each writes its own position."""
    patch = name == "tessellation-patch-input"
    if paired_patch and not patch:
        raise ValueError("Expected a per-patch input")
    bias = " + vec4(0, 0, 32, 0)" if paired_patch else ""
    shared = (
        "extra = position[1] + vec4(19, 37, 71, 107);"
        if paired_patch
        else "extra = vec4(0.0, 0.0, 0.0, 4.0);"
    )
    level = (
        2.0
        if name in (
            "tessellation-domain-isolines",
            "tessellation-spacing-fractional-even",
        )
        else 1.0
    )
    # Positive levels below one subdivide like one, but the evaluation stage
    # reads the distinct values written by the control stage.
    a, b, c, d, e, f = levels or (
        (0.875, 0.75, 0.625, 0.5, 0.375, 0.25)
        if name == "tessellation-level-input"
        else (level,) * 6
    )
    return f"""#version 320 es
precision highp float;
layout(vertices = {len(positions(name))}) out;
layout(location = 0) in vec4 position[];
layout(location = 0) out vec4 outPosition[];
{'layout(location = 1) patch out vec4 extra;' if patch else ''}
void main() {{
    outPosition[gl_InvocationID] = position[gl_InvocationID]{bias};
    if (gl_InvocationID == 0) {{
        {shared if patch else ''}
        gl_TessLevelOuter[0] = {a};
        gl_TessLevelOuter[1] = {b};
        gl_TessLevelOuter[2] = {c};
        gl_TessLevelOuter[3] = {d};
        gl_TessLevelInner[0] = {e};
        gl_TessLevelInner[1] = {f};
    }}
}}
"""


def modes(driver, stack, program, name, *, input_width):
    """Verify the linked control and evaluation modes before drawing this patch."""
    layout = _LAYOUTS[name]
    domain, width = _DOMAINS[layout.domain]
    # GL_TESS_CONTROL_OUTPUT_VERTICES through GL_TESS_GEN_POINT_MODE.
    expected = (
        width,
        domain,
        _SPACING[layout.spacing],
        0x0900 if layout.winding == "cw" else 0x0901,
        layout.points,
    )
    value = ctypes.c_int()
    for key, expected_value in enumerate(expected, 0x8E75):
        value.value = -1
        driver.glGetProgramiv(program, key, ctypes.byref(value))
        if value.value != expected_value:
            raise RuntimeError("tessellation layout differs from the expected draw")
    patch_vertices = 0x8E72
    get = driver._gl("glGetIntegerv", None, ctypes.c_uint, ctypes.c_void_p)
    get(patch_vertices, ctypes.byref(value))
    patch = driver._gl("glPatchParameteri", None, ctypes.c_uint, ctypes.c_int)
    stack.callback(patch, patch_vertices, value.value)
    patch(patch_vertices, input_width)
    value.value = -1
    get(patch_vertices, ctypes.byref(value))
    if value.value != input_width:
        raise RuntimeError("ES input patch width differs from the requested draw")
    return _PATCHES, (
        _POINTS
        if layout.points
        else _LINES if layout.domain == "isolines" else _TRIANGLES
    )


def coordinates(name):
    """Observe driver-defined primitive order independently of both shaders under test."""
    layout = _LAYOUTS[name]
    coord = (
        "gl_TessCoord" if layout.domain == "triangles" else "vec3(gl_TessCoord.xy, 0.0)"
    )
    return f"""#version 320 es
precision highp float;
layout({layout.domain}, {layout.spacing}, {layout.winding}{', point_mode' if layout.points else ''}) in;
layout(location = 0) in vec4 position[];
void main() {{ gl_Position = vec4({coord}, position[0].w); }}
"""


def _triangles(points):
    """Allow different primitive order and first vertex while preserving winding."""
    triples = []
    for i in range(0, len(points), 3):
        tri = points[i : i + 3]
        triples.append(min(tri, tri[1:] + tri[:1], tri[2:] + tri[:2]))
    return sorted(triples)


def _valid(layout, coords):
    x, y, z = (1, 0, 0), (0, 1, 0), (0, 0, 1)
    if layout.points:
        return sorted(coords) == sorted([x, y, z])
    if layout.domain == "isolines":
        segments = [((i, j, 0), (i + 0.5, j, 0)) for i in (0, 0.5) for j in (0, 0.5)]
        return sorted(zip(coords[::2], coords[1::2])) == sorted(segments)
    triangles = _triangles(coords)
    if layout.domain == "quads":
        # The driver may choose either diagonal.
        a, b = (0, 0, 0), (1, 1, 0)
        return triangles in (
            _triangles([a, x, y, x, b, y]),
            _triangles([a, x, b, a, b, y]),
        )
    if layout.spacing == "fractional_even_spacing":
        # Level two has six boundary vertices and one internal coordinate.
        # llvmpipe represents the centroid on a 16-bit fractional grid.
        # Reject unfamiliar precision instead of approximating output positions.
        low = (65536 // 3) / 65536
        centers = {v for v in coords if sorted(v) == [low, low, 1 - 2 * low]}
        if len(centers) != 1:
            return False
        center = centers.pop()
        ring = [x, (0.5, 0.5, 0), y, (0, 0.5, 0.5), z, (0.5, 0, 0.5)]
        fan = [p for i in range(6) for p in (ring[i - 1], ring[i], center)]
        return triangles == _triangles(fan)
    return triangles == _triangles([x, y, z] if layout.winding == "ccw" else [x, z, y])


def expected(name, read, guard):
    layout = _LAYOUTS[name]
    words = 4 * (layout.vertices + 1)
    data = read(coordinates(name), words)
    if not isinstance(data, bytes) or len(data) != words * 4:
        raise RuntimeError("incomplete tessellation coordinate readback")
    *rows, tail = struct.iter_unpack("=4f", data)
    coords = [v[:3] for v in rows]
    if (
        tail != (guard,) * 4
        or any(v[3] != 2 for v in rows)
        or not _valid(layout, coords)
    ):
        raise RuntimeError("invalid tessellation coordinate readback")
    for x, y, z in coords:
        if layout.domain == "quads":
            yield from (x / 2, 0, 8 * y, 2 * x)
        elif name == "tessellation-patch-input":
            yield from (x / 2, 0, 0, 2 * x + 4 * y)
        else:
            if name == "tessellation-level-input":
                x, y = 0.875, 0.375
            yield from (x / 2, y / 4, z / 8, 2 * x)
