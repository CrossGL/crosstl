"""Read a single mesh triangle, its winding and optionally one per-primitive output."""


def reader(name, *, location=0):
    declaration = ""
    value = "gl_FragCoord"
    if name == "mesh-per-primitive-output":
        declaration = f"""#extension GL_EXT_mesh_shader : require
layout(location = {location}) perprimitiveEXT in vec4 attributeColor;"""
        value = "attributeColor"
    elif name == "mesh-primitive-id":
        value = "vec4(gl_FragCoord.xy, float(gl_PrimitiveID), gl_FragCoord.w)"
    elif name != "mesh":
        raise ValueError(f"Unexpected triangle mesh probe {name}")
    return f"""#version 460
{declaration}
layout(location = 0) out vec4 observed;
void main() {{
    observed = gl_FrontFacing ? {value} : vec4(-17.0);
}}
"""


def expected(name):
    """The viewport maps the probe vertices to (1,1), (4,1), (1,3) in a 4x4 image."""
    pixels = []
    for y in range(4):
        for x in range(4):
            if (x, y) not in ((1, 1), (2, 1), (1, 2)):
                pixels.extend((-11, -12, -13, -14))
            elif name == "mesh-per-primitive-output":
                pixels.extend((1, 0, 0, 1))
            else:
                pixels.extend(
                    (x + 0.5, y + 0.5, 7 if name == "mesh-primitive-id" else 0, 1)
                )
    return pixels
