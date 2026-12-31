"""Measure each ES control point and the patch constants on four patches."""

import re

from . import gles_control
from . import gles_evaluation_pairs as evaluation
from . import gles_feedback

STAGE = "tessellation-control"
EXTRA = "tessellation-patch-output"
VERTICES = "tessellation-patch-vertices"
PROBES = gles_control.PROBES
GROUPS = {
    STAGE: "ExecutionModel.TessellationControl",
    EXTRA: "Decoration.Patch",
    VERTICES: "BuiltIn.PatchVertices",
}


def shape(source, name):
    """Require one writer per output and allow only bounded arithmetic reads."""
    # A continued comment could erase a required writer after preflight.
    if name not in GROUPS or "\\" in source:
        return False
    # SPIR-V imports include a final return. Normalize for preflight only.
    text = re.sub(r"\breturn;\s*}\s*$", "}", source)
    if not gles_feedback._shape(text, name):
        return False
    body = "".join(
        re.sub(r"//[^\n]*", "", text).removeprefix("#version 320 es\n").split()
    )
    before, _, writes = body.partition("voidmain(){")
    declarations = [
        "precisionhighpfloat",
        "precisionhighpint",
        "layout(vertices=3)out",
        "layout(location=0)invec4position[]",
        "layout(location=0)outvec4outPosition[]",
    ]
    if name == EXTRA:
        declarations.append("layout(location=1)patchoutvec4extra")
    normalized = before.replace("outPosition[3]", "outPosition[]")
    if sorted(normalized.split(";")) != sorted([*declarations, ""]):
        return False
    extra = r"extra=([^;]+);" if name == EXTRA else ""
    # Never admit dynamic indices, helpers or reads from a sibling invocation.
    levels = "".join(
        re.escape(f"gl_TessLevel{part}[{i}]=") + r"(?:0\.5|1\.0);"
        for part, i in (("Outer", 0), ("Outer", 1), ("Outer", 2), ("Inner", 0))
    )
    match = re.fullmatch(
        r"outPosition\[gl_InvocationID\]=([^;]+);if\(+gl_InvocationID==0\)+\{"
        + extra
        + levels
        + r"\}\}",
        writes,
    )
    if not match:
        return False
    for value in match.groups():
        if "++" in value or "--" in value:
            return False
        if name == VERTICES:
            value = value.replace("float(gl_PatchVerticesIn)", "0")
        value = re.sub(r"position\[(?:gl_InvocationID|[012])\]|vec4", "0", value)
        if not re.fullmatch(r"[0-9.,()\-+*]+", value):
            return False
    return True


def expected(name, *, input_points=3):
    """The original paired shaders use unit levels, unlike the direct ES tests."""
    import numpy as np

    values = []
    scale = input_points if name == VERTICES else 2
    points = evaluation.positions(input_points)
    for corner, (_, point) in enumerate(
        evaluation._triangles(evaluation.STAGE, input_points)
    ):
        values.extend(scale * component for component in point)
        values.extend((1, 1, 1, 1))
        if name == EXTRA:
            # Every patch emits the same unscaled first input for all corners.
            values.extend(points[corner // 3 * input_points])
    values.extend([gles_feedback._GUARD] * (3 * (12 if name == EXTRA else 8) + 4))
    return np.asarray(values, dtype="<f4").view("<u4")


def read(driver, shader, name, *, input_points=3):
    evaluation.calibrate(driver, evaluation.STAGE, input_points=input_points)
    return gles_feedback._read(
        driver,
        shader,
        name,
        len(expected(name, input_points=input_points)),
        positions=evaluation.positions(input_points),
        patch=(gles_control.evaluation(name), input_points),
    )
