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


def _hull_shape(body, name):
    """Check both helpers, including every level, before linking the raw hull."""
    if name not in (STAGE, EXTRA):
        return False
    extra = name == EXTRA
    # Only the input expressions and in-range levels may vary. In particular,
    # every invocation must reach the same barrier after its one indexed store.
    wrapper = f"""
        precision highp float;
        precision highp int;
        struct ControlPoint {{ vec4 position; }};
        struct PatchConstants {{ float edges[3]; float inside; {'vec4 extra;' if extra else ''} }};
        layout(location = 0) out vec4 tc_out_position[3];
        {'layout(location = 1) patch out vec4 tc_patch_extra;' if extra else ''}
        layout(location = 0) in vec4 tc_in_position[];
        ControlPoint main_control_point(uint id);
        PatchConstants constants();
        ControlPoint main_control_point(uint id) {{
            ControlPoint output_;
            output_.position = POINT;
            return output_;
        }}
        PatchConstants constants() {{
            PatchConstants output_;
            output_.edges[0] = LEVEL;
            output_.edges[1] = LEVEL;
            output_.edges[2] = LEVEL;
            output_.inside = LEVEL;
            {'output_.extra = PATCH;' if extra else ''}
            return output_;
        }}
        layout(vertices = 3) out;
        void main() {{
            ControlPoint hs_point = main_control_point(uint(gl_InvocationID));
            tc_out_position[gl_InvocationID] = hs_point.position;
            barrier();
            if ((gl_InvocationID == 0)) {{
                PatchConstants hs_patch = constants();
                gl_TessLevelOuter[0] = hs_patch.edges[0];
                gl_TessLevelOuter[1] = hs_patch.edges[1];
                gl_TessLevelOuter[2] = hs_patch.edges[2];
                gl_TessLevelInner[0] = hs_patch.inside;
                {'tc_patch_extra = hs_patch.extra;' if extra else ''}
            }}
        }}
    """
    pattern = re.escape("".join(wrapper.split()))
    pattern = pattern.replace("LEVEL", r"(?:1\.0|0\.5)")
    match = re.fullmatch(
        pattern.replace("POINT", "([^;]+)").replace("PATCH", "([^;]+)"), body
    )
    if not match:
        return False
    for i, value in enumerate(match.groups()):
        # The control-point index is only in scope in the first helper.
        if i == 0:
            value = value.replace("tc_in_position[id]", "0")
        remainder = re.sub(r"tc_in_position\[[012]\]|vec4", "0", value)
        if (
            "++" in value
            or "--" in value
            or not re.fullmatch(r"[0-9.,()\-+*]+", remainder)
        ):
            return False
    return True


def shape(source, name, *, hull=False):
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
    if hull:
        return _hull_shape(body, name)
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


def _observer(clockwise):
    return "tessellation-winding-cw" if clockwise else evaluation.STAGE


def expected(name, *, input_points=3, clockwise=False):
    """The original paired shaders use unit levels, unlike the direct ES tests."""
    import numpy as np

    values = []
    scale = input_points if name == VERTICES else 2
    points = evaluation.positions(input_points)
    for corner, (_, point) in enumerate(
        evaluation._triangles(_observer(clockwise), input_points)
    ):
        values.extend(scale * component for component in point)
        values.extend((1, 1, 1, 1))
        if name == EXTRA:
            # Every patch emits the same unscaled first input for all corners.
            values.extend(points[corner // 3 * input_points])
    values.extend([gles_feedback._GUARD] * (3 * (12 if name == EXTRA else 8) + 4))
    return np.asarray(values, dtype="<f4").view("<u4")


def read(driver, shader, name, *, input_points=3, clockwise=False):
    evaluation.calibrate(driver, _observer(clockwise), input_points=input_points)
    return gles_feedback._read(
        driver,
        shader,
        name,
        len(expected(name, input_points=input_points, clockwise=clockwise)),
        positions=evaluation.positions(input_points),
        patch=(gles_control.evaluation(name, clockwise=clockwise), input_points),
        clockwise=clockwise,
    )
