"""Observe control points and patch constants via the linked evaluation stage."""

import re

from . import gles_tessellation

PROBES = {
    "tessellation-control": "stage",
    "tessellation-patch-output": "graphics",
    "tessellation-patch-vertices": "graphics",
}
NATIVE_MISMATCH = (
    "native tessellation control feedback differs from the expected values"
)


def accepts(feature):
    return (
        feature.language == "gles"
        and feature.stage == "tessellation-control"
        and feature.name in PROBES
        and PROBES[feature.name] == feature.category
        and not (
            feature.signature
            or feature.spelling
            or feature.crossgl
            or feature.counterpart
            or feature.target
            or feature.extension
        )
    )


def shape(text, name):
    """Only draw a single writer for each output and no conditional barriers."""
    patch = name == "tessellation-patch-output"
    text = re.sub(r"//[^\n]*", "", text)
    if (
        not text.startswith("#version 320 es\n")
        or "/*" in text
        or text.count("#") != 1
        or "layout(vertices = 3) out;" not in text
        or len(re.findall(r"\bin\b", text)) != 1
        or len(re.findall(r"\bout\b", text)) != 2 + patch
        or not re.search(r"layout\(location = 0\) in vec4 \w+\[\];", text)
        or len(re.findall(r"\bif\b", text)) != 1
    ):
        return False
    point = re.search(r"layout\(location = 0\) out vec4 (\w+)\[3?\];", text)
    declarations, _, main = text.partition("void main() {")
    guarded = re.search(
        r"\bif \(\(?gl_InvocationID == 0\)?\) \{([^{}]*)\}\s*\}\s*$", main
    )
    if not point or not guarded or "barrier" in declarations:
        return False
    # The structured hull emits a control-point helper and a top-level barrier.
    # Nothing may bypass the indexed write or make that barrier conditional.
    output = point.group(1)
    if len(re.findall(rf"\b{output}\b", text)) != 2 or not re.fullmatch(
        r"\s*(?:ControlPoint hs_point = main_control_point\(uint\(gl_InvocationID\)\);\s*)?"
        rf"{output}\[gl_InvocationID\] = [^;{{}}]+;\s*(?:barrier\(\);\s*)?",
        main[: guarded.start()],
    ):
        return False

    body = guarded.group(1).strip()
    constants = "PatchConstants hs_patch = constants();"
    if body.startswith(constants):
        body = body[len(constants) :].strip()
    writes = {
        "gl_TessLevelOuter[0]",
        "gl_TessLevelOuter[1]",
        "gl_TessLevelOuter[2]",
        "gl_TessLevelInner[0]",
    }
    if patch:
        extra = re.search(r"layout\(location = 1\) patch out vec4 (\w+);", text)
        if not extra or len(re.findall(rf"\b{extra.group(1)}\b", text)) != 2:
            return False
        writes.add(extra.group(1))
    # A missing level, another writer, or control flow inside the guard can
    # leave a patch undefined. Accept only simple assignments to all outputs.
    for statement in body.splitlines():
        lhs, _, rhs = statement.strip().partition(" = ")
        if lhs not in writes or not re.fullmatch(r"[\w.\[\] ()+*/-]+;", rhs):
            return False
        writes.remove(lhs)
    return not writes and text.count("gl_TessLevel") == 4


def positions(name):
    # Four inputs make a hard-coded output width of three observable.
    width = 4 if name == "tessellation-patch-vertices" else 3
    return gles_tessellation.CONTROL_POINTS[:width]


def evaluation(name, *, clockwise=False):
    patch = name == "tessellation-patch-output"
    return f"""#version 320 es
precision highp float;
layout(triangles, equal_spacing, {'cw' if clockwise else 'ccw'}) in;
layout(location = 0) in vec4 outPosition[];
{'layout(location = 1) patch in vec4 extra;' if patch else ''}
layout(location = 0) out vec4 levels;
{'layout(location = 1) out vec4 patchValue;' if patch else ''}
void main() {{
    gl_Position = outPosition[0] * gl_TessCoord.x + outPosition[1] * gl_TessCoord.y
                + outPosition[2] * gl_TessCoord.z;
    levels = vec4(gl_TessLevelOuter[0], gl_TessLevelOuter[1], gl_TessLevelOuter[2], gl_TessLevelInner[0]);
    {'patchValue = extra;' if patch else ''}
}}
"""


def expected(name, points, guard):
    """The independent coordinate draw supplies the driver's triangle order."""
    patch = name == "tessellation-patch-output"
    scale = 4 if name == "tessellation-patch-vertices" else 2
    for _ in range(3):
        for _ in range(4):
            yield next(points) * scale
        yield from (0.875, 0.75, 0.625, 0.5)
        if patch:
            yield from positions(name)[0]
    # Leave room for one whole unexpected primitive, including its varyings.
    yield from (guard,) * (3 * (12 if patch else 8))
