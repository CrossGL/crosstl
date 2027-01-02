"""Observe ES domain positions on the same patches as Vulkan."""

import re
import tempfile

from . import gles_feedback, gles_tessellation, validators, vulkan_tessellation

STAGE = "tessellation-evaluation"
PROBES = gles_tessellation.PROBES
GROUPS = {
    STAGE: "ExecutionModel.TessellationEvaluation",
    **{
        name: f"ExecutionMode.{mode}"
        for name, mode in vulkan_tessellation.SPACING.items()
    },
    vulkan_tessellation.PATCH_INPUT: "Decoration.Patch",
    vulkan_tessellation.QUADS: "ExecutionMode.Quads",
    vulkan_tessellation.ISOLINES: "ExecutionMode.Isolines",
    "tessellation-level-input": "BuiltIn.TessLevelOuter BuiltIn.TessLevelInner",
    "tessellation-winding-cw": "ExecutionMode.VertexOrderCw",
    "tessellation-point-mode": "ExecutionMode.PointMode",
}


# Match the vertex and control stages in tests.conformance.vulkan_patches.
def positions(input_points):
    if input_points not in (3, 32):
        raise ValueError("unsupported input patch size")
    return tuple(
        (i, i * i, 13 - 2 * i, 1 + i**3) for i in range(1, 4 * input_points + 1)
    )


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


def _wrapper(corners, *, patch=False):
    """Require the HLSL/Slang domain wrapper to initialize every constant."""
    fields = [f"float edges[{corners}];"]
    copies = [f"ds_patch.edges[{i}] = gl_TessLevelOuter[{i}];" for i in range(corners)]
    if corners == 3:
        fields.append("float inside;")
        copies.append("ds_patch.inside = gl_TessLevelInner[0];")
    elif corners == 4:
        fields.append("float inside[2];")
        copies.extend(
            f"ds_patch.inside[{i}] = gl_TessLevelInner[{i}];" for i in range(2)
        )
    if patch:
        fields.append("vec4 extra;")
        copies.append("ds_patch.extra = te_patch_extra;")
    size = 3 if corners == 3 else 2
    coord = "gl_TessCoord" if corners == 3 else "gl_TessCoord.xy"
    signature = f"vec4 main_domain_point(PatchConstants constants, vec{size} coord)"
    return f"""struct ControlPoint {{ vec4 position; }};
struct PatchConstants {{ {' '.join(fields)} }};
layout(location = 0) in vec4 te_in_position[];
{signature};
{signature} {{ return VALUE; }}
void main() {{
    PatchConstants ds_patch;
    {' '.join(copies)}
    vec4 ds_vertex = main_domain_point(ds_patch, {coord});
    gl_Position = ds_vertex;
}}"""


def shape(source, name):
    """Permit arithmetic damage, never an unverified control point or level read."""
    text = re.sub(r"//[^\n]*|/\*.*?\*/", " ", source, flags=re.S)
    if name not in GROUPS or not gles_feedback._shape(text, name):
        return False
    body = "".join(text.split()).removeprefix(
        "#version320esprecisionhighpfloat;precisionhighpint;"
    )
    domain = vulkan_tessellation.domain(name)
    corners = {"quads": 4, "isolines": 2, "triangles": 3}[domain]
    winding = "cw" if name == "tessellation-winding-cw" else "ccw"
    points = ",point_mode" if name == "tessellation-point-mode" else ""
    spacing = gles_tessellation._LAYOUTS[name].spacing
    layout = f"layout({domain},{spacing},{winding}{points})in;"
    if domain == "isolines" and layout not in body:
        layout = "layout(isolines,equal_spacing)in;"
    if body.count(layout) != 1:
        return False
    body = body.replace(layout, "")
    patch = name == vulkan_tessellation.PATCH_INPUT
    wrapper = "main_domain_point" in body
    if wrapper and name in vulkan_tessellation.SPACING:
        return False
    if patch:
        field = "te_patch_extra" if wrapper else "extra"
        declaration = f"layout(location=1)patchinvec4{field};"
        if body.count(declaration) != 1 or "\\" in source:
            return False
        body = body.replace(declaration, "")
    if wrapper:
        pattern = re.escape("".join(_wrapper(corners, patch=patch).split())).replace(
            "VALUE", "([^;]+)"
        )
    else:
        pattern = r"layout\(location=0\)invec4position\[\];voidmain\(\)\{gl_Position=([^;]+);(?:return;)?\}"
    variable = "te_in_position" if wrapper else "position"
    reads = rf"{variable}\[[0-{corners-1}]\]"
    if patch:
        reads += r"|constants\.extra" if wrapper else r"|extra"
    if domain == "triangles":
        reads += (
            r"|constants\.(?:edges\[[012]\]|inside)|coord\.[xyz]"
            if wrapper
            else r"|gl_TessLevel(?:Outer\[[012]\]|Inner\[0\])|gl_TessCoord(?:\.[xyz]|\[[012]\])"
        )
    else:
        reads += r"|coord\.[xy]" if wrapper else r"|gl_TessCoord(?:\.[xy]|\[[01]\])"
    match = re.fullmatch(pattern, body)
    if not match:
        return False
    expression = re.sub(reads + r"|vec4", "0", match[1])
    return bool(re.fullmatch(r"[0-9.,()\-+*]+", expression))


def _triangles(name, input_points=3):
    # llvmpipe starts at the second corner. Check the order on an independent
    # coordinate draw before using it. Never sort the outputs under test.
    x, y, z = (1, 0, 0), (0, 1, 0), (0, 0, 1)
    order = (y, x, z) if name == "tessellation-winding-cw" else (y, z, x)
    points = positions(input_points)
    for start in range(0, len(points), input_points):
        a, b, c = points[start : start + 3]
        if name == vulkan_tessellation.PATCH_INPUT:
            a = (a[0], a[1], a[2] + 32, a[3])
            b = (b[0] + 19, b[1] + 37, b[2] + 71, b[3] + 107)
            c = (0, 0, 0, 0)
        for i, j, k in order:
            coords = (i, j, k, a[3])
            if name == "tessellation-level-input":
                i, j = 0.25, 0.75
            yield coords, tuple(i * u + j * v + k * w for u, v, w in zip(a, b, c))


def _fractional(name):
    """Predict llvmpipe's ordered coordinates on its 16-bit fractional grid.

    Even spacing emits a six-triangle fan. Odd spacing at level two
    interpolates halfway to the level-three inset of 2/9. The calibration
    draw checks all coordinates and their order before reading any probe.
    """
    x, y, z = (1, 0, 0), (0, 1, 0), (0, 0, 1)
    if name == vulkan_tessellation.EVEN:
        third = (65536 // 3) / 65536
        center = (third, third, 1 - 2 * third)
        ring = (y, (0, 0.5, 0.5), z, (0.5, 0, 0.5), x, (0.5, 0.5, 0))
        triangles = [(ring[i], ring[(i + 1) % 6], center) for i in range(6)]
    else:
        inset = round(65536 / 9) / 65536
        high = 1 - 2 * inset
        ix = (high, inset, inset)
        iy = (inset, high, inset)
        iz = (inset, inset, high)
        triangles = [
            (iy, y, iz),
            (iz, y, z),
            (iz, z, ix),
            (ix, z, x),
            (ix, x, iy),
            (iy, x, y),
            (iy, iz, ix),
        ]
    for scale in (1, 4):
        for triangle in triangles:
            for i, j, k in triangle:
                coords = (i, j, k, 2 * scale)
                yield coords, (
                    i * scale / 2,
                    j * scale / 4,
                    k * scale / 8,
                    2 * i * scale,
                )


def _domain_vertices(name):
    """The quad diagonal and line order are checked before comparing values."""

    def basis(i):
        return i, i * i, 37 - 2 * i, 1 + i**3

    quad = name == vulkan_tessellation.QUADS
    for start in (1, 4, 7, 10):
        last = start + (3 if quad else 1)
        if quad:
            coords = ((0, 0), (1, 0), (0, 1), (1, 0), (1, 1), (0, 1))
        else:
            lines = 1 if start == 1 else 2
            coords = ((x, i / 2) for i in range(lines) for x in (0, 1))
        a, b = basis(start), basis(last)
        for x, y in coords:
            yield (x, y, 0, a[3]), tuple(x * u + y * v for u, v in zip(a, b))


def _values(name, coordinates=False, *, input_points=3):
    import numpy as np

    if name in vulkan_tessellation.SPACING:
        if input_points != 3:
            raise ValueError("Fractional spacing requires three input points")
        vertices = _fractional(name)
    elif vulkan_tessellation.domain(name) == "triangles":
        vertices = _triangles(name, input_points)
    else:
        vertices = _domain_vertices(name)
    values = []
    for coord, position in vertices:
        values.extend(coord if coordinates else position)
    values.extend([gles_feedback._GUARD] * 4)
    return np.asarray(values, dtype="<f4").view("<u4")


def expected(name):
    return _values(name)


def _control(domain):
    # Each patch has three inputs. Emit a fresh basis of two or four points
    # using only its first input, matching the Vulkan domain fixture.
    width = {"quads": 4, "isolines": 2}[domain]
    level = "(i == 1.0 ? 1.0 : 2.0)" if domain == "isolines" else "1.0"
    return f"""#version 320 es
precision highp float;
layout(vertices = {width}) out;
layout(location = 0) in vec4 supplied[];
layout(location = 0) out vec4 positions[];
void main() {{
    float i = supplied[0].x + float(gl_InvocationID);
    positions[gl_InvocationID] = vec4(i, i*i, 37.0 - 2.0*i, 1.0 + i*i*i);
    if (gl_InvocationID == 0) {{
        gl_TessLevelOuter[0] = {level};
        gl_TessLevelOuter[1] = 1.0;
        gl_TessLevelOuter[2] = 1.0;
        gl_TessLevelOuter[3] = 1.0;
        gl_TessLevelInner[0] = 1.0;
        gl_TessLevelInner[1] = 1.0;
    }}
}}
"""


def calibrate(driver, name, *, input_points=3):
    calibration = _values(name, coordinates=True, input_points=input_points)
    domain = vulkan_tessellation.domain(name)
    if name in vulkan_tessellation.SPACING:
        from tests.conformance import vulkan_patches

        control = (
            "#version 320 es\nprecision highp float;\n"
            + vulkan_patches.FRACTIONAL_CONTROL_BODY
        )
    elif domain == "triangles":
        control = gles_tessellation.control(
            name, levels=_LEVELS, paired_patch=name == vulkan_tessellation.PATCH_INPUT
        )
    else:
        control = _control(domain)

    def feedback(source):
        return gles_feedback._read(
            driver,
            source,
            name,
            len(calibration),
            positions=positions(input_points),
            patch=(control, input_points),
        )

    if feedback(gles_tessellation.coordinates(name)) != calibration.tobytes():
        raise RuntimeError("unverified ES patch coordinates, order or guard")
    return feedback


def read(driver, shader, name):
    return calibrate(driver, name)(shader)
