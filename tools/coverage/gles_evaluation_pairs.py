"""Observe ES domain positions on the same four patches as Vulkan."""

import re
import tempfile

from . import gles_feedback, gles_tessellation, validators

STAGE = "tessellation-evaluation"
PROBES = gles_tessellation.PROBES
GROUPS = {
    STAGE: "ExecutionModel.TessellationEvaluation",
    "tessellation-level-input": "BuiltIn.TessLevelOuter BuiltIn.TessLevelInner",
    "tessellation-winding-cw": "ExecutionMode.VertexOrderCw",
    "tessellation-point-mode": "ExecutionMode.PointMode",
}

# Match the vertex and control stages in tests.conformance.vulkan_patches.
_POSITIONS = tuple((i, i * i, 13 - 2 * i, 1 + i**3) for i in range(1, 13))
_LEVELS = (0.25, 0.5, 1.0, 0.125, 0.75, 0.875)


def select(source):
    """Check the raw ES file before selecting the guarded domain stage."""
    if "GL_TESS_" not in source:
        return source, ""
    if not validators.command("glslangValidator"):
        return "", "missing glslangValidator for guarded ES evaluation shader"
    with tempfile.TemporaryDirectory() as scratch:
        selected, error = validators.gles_patch_source(source, STAGE, scratch)
    if error:
        reason = "validation timed out" if error.timed_out else "validation failed"
        return "", f"guarded ES evaluation {reason}\n{error.log}"
    return selected, ""


# Only the generated HLSL/Slang wrapper uses a patch-constant structure.
# Require every field to be initialized before the sole helper call.
_DOMAIN = """struct ControlPoint { vec4 position; };
struct PatchConstants { float edges[3]; float inside; };
layout(location = 0) in vec4 te_in_position[];
vec4 main_domain_point(PatchConstants constants, vec3 coord);
vec4 main_domain_point(PatchConstants constants, vec3 coord) {
    return VALUE;
}
void main() {
    PatchConstants ds_patch;
    ds_patch.edges[0] = gl_TessLevelOuter[0];
    ds_patch.edges[1] = gl_TessLevelOuter[1];
    ds_patch.edges[2] = gl_TessLevelOuter[2];
    ds_patch.inside = gl_TessLevelInner[0];
    vec4 ds_vertex = main_domain_point(ds_patch, gl_TessCoord);
    gl_Position = ds_vertex;
}"""


def shape(source, name):
    """Permit arithmetic damage, never an unverified control point or level read."""
    text = re.sub(r"//[^\n]*|/\*.*?\*/", " ", source, flags=re.S)
    if name not in GROUPS or not gles_feedback._shape(text, name):
        return False
    body = "".join(text.split()).removeprefix(
        "#version320esprecisionhighpfloat;precisionhighpint;"
    )
    winding = "cw" if name == "tessellation-winding-cw" else "ccw"
    points = ",point_mode" if name == "tessellation-point-mode" else ""
    layout = f"layout(triangles,equal_spacing,{winding}{points})in;"
    if body.count(layout) != 1:
        return False
    body = body.replace(layout, "")
    if "main_domain_point" in body:
        pattern = re.escape("".join(_DOMAIN.split())).replace("VALUE", "([^;]+)")
        reads = (
            r"te_in_position\[[012]\]|constants\.(?:edges\[[012]\]|inside)|coord\.[xyz]"
        )
    else:
        pattern = r"layout\(location=0\)invec4position\[\];voidmain\(\)\{gl_Position=([^;]+);(?:return;)?\}"
        reads = r"position\[[012]\]|gl_TessLevel(?:Outer\[[012]\]|Inner\[0\])|gl_TessCoord(?:\.[xyz]|\[[012]\])"
    match = re.fullmatch(pattern, body)
    if not match:
        return False
    expression = re.sub(reads + r"|vec4", "0", match[1])
    return bool(re.fullmatch(r"[0-9.,()\-+*]+", expression))


def _values(name, coordinates=False):
    import numpy as np

    # llvmpipe starts at the second corner. Check the order on an independent
    # coordinate draw before using it. Never sort the outputs under test.
    x, y, z = (1, 0, 0), (0, 1, 0), (0, 0, 1)
    order = (y, x, z) if name == "tessellation-winding-cw" else (y, z, x)
    values = []
    for start in range(0, len(_POSITIONS), 3):
        a, b, c = _POSITIONS[start : start + 3]
        for i, j, k in order:
            if coordinates:
                values.extend((i, j, k, a[3]))
                continue
            if name == "tessellation-level-input":
                i, j = 0.25, 0.75
            values.extend(i * u + j * v + k * w for u, v, w in zip(a, b, c))
    values.extend([gles_feedback._GUARD] * 4)
    return np.asarray(values, dtype="<f4").view("<u4")


def expected(name):
    return _values(name)


def read(driver, shader, name):
    calibration = _values(name, coordinates=True)
    control = gles_tessellation.control(name, levels=_LEVELS)

    def feedback(source):
        return gles_feedback._read(
            driver,
            source,
            name,
            len(calibration),
            positions=_POSITIONS,
            patch=(control, 3),
        )

    if feedback(gles_tessellation.coordinates(name)) != calibration.tobytes():
        raise RuntimeError("unverified ES patch coordinates, order or guard")
    return feedback(shader)
