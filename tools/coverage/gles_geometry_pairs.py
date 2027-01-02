"""Capture ES vertex positions with the Vulkan geometry fixture's input data."""

import re

from . import gles_feedback, gles_geometry, vulkan_geometry

STAGE = "geometry"
PROBES = gles_geometry.PROBES
GROUPS = {
    **{
        name: f"ExecutionMode.{mode}"
        for name, (mode, _) in vulkan_geometry.STRIPS.items()
    },
    "geometry": "ExecutionModel.Geometry",
    vulkan_geometry.INSTANCED: "ExecutionMode.Invocations BuiltIn.InvocationId",
    "geometry-input-lines": "ExecutionMode.InputLines",
    "geometry-input-triangles": "ExecutionMode.Triangles",
    "geometry-input-lines-adjacency": "ExecutionMode.InputLinesAdjacency",
    "geometry-input-triangles-adjacency": "ExecutionMode.InputTrianglesAdjacency",
}


def _strip_positions(count):
    """Corner supplied at location zero by vulkan_strips.vertex, in clip space."""
    xs, ys = (
        ((-1.0, 0.0), (-0.75, 0.25))
        if count == 2
        else ((-0.875, 0.125), (-0.875, 0.125))
    )
    return tuple((xs[i % 2], ys[i // 2], (i + 1) / 8, 1.0) for i in range(4))


def _strip_words(count, visible):
    # Feedback preserves the order of all endpoints, even when the
    # homogeneous coordinates collapse to one pixel after division.
    for i in range(4):
        x = i % 2 - 1.0 + (0.125 if count == 3 else 0)
        y = i // 2 - 1.0 + (0.125 if count == 3 else 0.25)
        z = (i + 1) / 8
        for j in range(count):
            if not visible:
                yield from (v * (j + 1) for v in (x, y, z, 1))
                continue
            delta = 1.0 if count == 2 else 0.875
            yield from (x + delta * (j == 1), y + delta * (j == 2), z, 1.0)


def expected(name, *, visible=False):
    """ES captures clip coordinates before the Vulkan point reader's perspective divide."""
    import numpy as np

    if name in vulkan_geometry.STRIPS:
        _, count = vulkan_geometry.STRIPS[name]
        words = list(_strip_words(count, visible))
        return np.asarray(words + [gles_feedback._GUARD] * 4, dtype="<f4").view("<u4")
    words = []
    for i, (x, y) in enumerate(((0, 2), (1, 0), (2, 3), (3, 1))):
        w = 2 << i
        # The first invocation preserves the shared input, the second doubles
        # every coordinate. Capture the two vectors separately in primitive order.
        scales = (w // 2, w) if name == vulkan_geometry.INSTANCED else (w,)
        for scale in scales:
            words.extend(
                (
                    (x * 0.5 - 0.75) * scale,
                    (y * 0.5 - 0.75) * scale,
                    (i + 1) * scale / 8,
                    scale,
                )
            )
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
    vertices = gles_geometry._LAYOUTS[name].vertices
    output = {1: "points", 2: "line_strip", 3: "triangle_strip"}[vertices]
    # Preserve the arity and topology, including the adjacency vertices.
    # The actual linked program's modes are also checked before drawing.
    for declaration in (
        "#version 320 es",
        "precision highp float;",
        "precision highp int;",
        f"layout({output}, max_vertices = {vertices}) out;",
    ):
        if header.count(declaration) != 1:
            return False
        header = header.replace(declaration, "")
    instanced = name == vulkan_geometry.INSTANCED
    if instanced:
        mode = "points"
    count = ", invocations = 2" if instanced else "(?:, invocations = 1)?"
    header, matched = re.subn(rf"layout\({mode}{count}\) in;", "", header, count=1)
    if not matched:
        return False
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
    # Every emission requires a fresh position. Leave the values to the readback.
    statements = " ".join(body.split())
    local = instanced and statements.startswith("uint id = uint(gl_InvocationID); ")
    if local:
        statements = statements.removeprefix("uint id = uint(gl_InvocationID); ")
    if wrapped:
        if not statements.startswith("GeometryOut output_; "):
            return False
        statements = statements.removeprefix("GeometryOut output_; ")
    write = (
        r"output_\.position = ([^;]+); gl_Position = output_\.position;"
        if wrapped
        else r"gl_Position = ([^;]+);"
    )
    for _ in range(vertices):
        match = re.match(write + r" EmitVertex\(\); ", statements)
        if not match:
            return False
        expr = re.sub(rf"\b{variable}\[[0-{width-1}]\]|\bvec4\b", "", match[1])
        if instanced:
            if local:
                expr = re.sub(r"\b(?:id|[0-9]+u)\b", "", expr)
            expr = re.sub(r"\b(?:float|int|uint|gl_InvocationID)\b", "", expr)
        if not re.fullmatch(r"[0-9 .(),*+\-]*", expr):
            return False
        statements = statements[match.end() :]
    return statements in ("EndPrimitive(); }", "EndPrimitive(); return; }")


def read(driver, source, name):
    from tests.conformance import vulkan_geometry as scene

    return gles_feedback._read(
        driver,
        source,
        name,
        expected(name).size,
        positions=(
            _strip_positions(vulkan_geometry.STRIPS[name][1])
            if name in vulkan_geometry.STRIPS
            else tuple(scene.positions(vulkan_geometry.TOPOLOGIES[name]))
        ),
    )
