"""Capture one ES point per primitive with the Vulkan geometry fixture's input data."""

import re

from . import gles_feedback, gles_geometry, vulkan_geometry

STAGE = "geometry"
PROBES = gles_geometry.PROBES
GROUPS = {
    "geometry": "ExecutionModel.Geometry",
    "geometry-input-lines": "ExecutionMode.InputLines",
    "geometry-input-triangles": "ExecutionMode.Triangles",
    "geometry-input-lines-adjacency": "ExecutionMode.InputLinesAdjacency",
    "geometry-input-triangles-adjacency": "ExecutionMode.InputTrianglesAdjacency",
}


def expected(name):
    """ES captures clip coordinates before the Vulkan point reader's perspective divide."""
    import numpy as np

    words = []
    for i, (x, y) in enumerate(((0, 2), (1, 0), (2, 3), (3, 1))):
        w = 2 << i
        words.extend(((x * 0.5 - 0.75) * w, (y * 0.5 - 0.75) * w, (i + 1) * w / 8, w))
    return np.asarray(words + [gles_feedback._GUARD] * 4, dtype="<f4").view("<u4")


def shape(source, name):
    if name not in GROUPS:
        return False
    code = re.sub(r"//[^\n]*|/\*.*?\*/", " ", source, flags=re.S)
    if not gles_feedback._shape(code, name):
        return False
    header, _, body = code.partition("void main() {")
    mode = vulkan_geometry.TOPOLOGIES[name].replace("-", "_")
    width = gles_geometry._LAYOUTS[name].width
    # Preserve the arity and topology, including the adjacency vertices.
    # The actual linked program's modes are also checked before drawing.
    for declaration in (
        "#version 320 es",
        "precision highp float;",
        "precision highp int;",
        "layout(points, max_vertices = 1) out;",
    ):
        if header.count(declaration) != 1:
            return False
        header = header.replace(declaration, "")
    header = re.sub(rf"layout\({mode}(?:, invocations = 1)?\) in;", "", header, count=1)
    # HLSL and Slang emit a single-field temporary before the stream append.
    wrapped = "GeometryOut" in header
    variable = "in_position" if wrapped else "position"
    if wrapped:
        header = header.replace("struct GeometryOut {\n    vec4 position;\n};", "", 1)
    if header.strip() not in (
        f"layout(location = 0) in vec4 {variable}[];",
        f"layout(location = 0) in vec4 {variable}[{width}];",
    ):
        return False
    # Require a single, unconditional emission of a freshly defined position.
    # Leave the choice of vertices and numeric values to the readback.
    statements = " ".join(body.split())
    write = (
        r"GeometryOut output_; output_\.position = ([^;]+); gl_Position = output_\.position;"
        if wrapped
        else r"gl_Position = ([^;]+);"
    )
    match = re.fullmatch(
        write + r" EmitVertex\(\); EndPrimitive\(\); (?:return; )?}", statements
    )
    if not match:
        return False
    expr = re.sub(rf"\b{variable}\[[0-{width-1}]\]|\bvec4\b", "", match[1])
    return bool(re.fullmatch(r"[0-9 .(),*+\-]*", expr))


def read(driver, source, name):
    from tests.conformance import vulkan_geometry as scene

    return gles_feedback._read(
        driver,
        source,
        name,
        expected(name).size,
        positions=tuple(scene.positions(vulkan_geometry.TOPOLOGIES[name])),
    )
