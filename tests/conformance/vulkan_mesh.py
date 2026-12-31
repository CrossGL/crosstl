"""Read mesh triangles, their winding and optionally one per-primitive output."""


def route(name):
    return (
        name
        if name in ("mesh-layer", "mesh-viewport-index", "mesh-workgroup-id")
        else "mesh"
    )


def reader(name, *, location=0):
    declaration = ""
    value = "gl_FragCoord"
    if name == "mesh-per-primitive-output":
        declaration = f"""#extension GL_EXT_mesh_shader : require
layout(location = {location}) perprimitiveEXT in vec4 attributeColor;"""
        value = "attributeColor"
    elif name == "mesh-primitive-id":
        value = "vec4(gl_FragCoord.xy, float(gl_PrimitiveID), gl_FragCoord.w)"
    elif name not in ("mesh", "mesh-layer", "mesh-viewport-index", "mesh-workgroup-id"):
        raise ValueError(f"Unexpected triangle mesh probe {name}")
    return f"""#version 460
{declaration}
layout(location = 0) out vec4 observed;
void main() {{
    observed = gl_FrontFacing ? {value} : vec4(-17.0);
}}
"""


def expected(name):
    """The base viewport maps the vertices to (1,1), (4,1), (1,3) in a 4x4 image."""
    # The layer probe draws only in layer one. Viewport one moves the
    # triangle one pixel right and confines writes to the right half.
    pixels = [-11, -12, -13, -14] * 16 if name == "mesh-layer" else []
    left = 2 if name == "mesh-viewport-index" else 1
    # Workgroup zero is degenerate. The left half sees only group zero,
    # the right half also sees group one with vertices (1,1), (5,1), (1,3).
    if name == "mesh-workgroup-id":
        left = 2
        covered = ((0, 1), (1, 1))
    else:
        covered = ((0, 1), (1, 1), (0, 2))
    for y in range(4):
        for x in range(4):
            if (x - left, y) not in covered:
                pixels.extend((-11, -12, -13, -14))
            elif name == "mesh-per-primitive-output":
                pixels.extend((1, 0, 0, 1))
            else:
                pixels.extend(
                    (x + 0.5, y + 0.5, 7 if name == "mesh-primitive-id" else 0, 1)
                )
    return pixels
