"""Read mesh primitives, triangle winding and optional per-primitive values."""

# Dispatch one mesh workgroup per task. Mesh WorkgroupId is always zero,
# so it cannot stand in for the payload from the second task.
TASK = """#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 1) in;
struct Payload { uint value; };
taskPayloadSharedEXT Payload payload;
void main() {
    payload.value = gl_WorkGroupID.x;
    EmitMeshTasksEXT(1, 1, 1);
}
"""

_GROUPS = ("mesh-workgroup-id", "mesh-task-payload")
_POINTS_LINES = ("mesh-output-points", "mesh-output-lines")


def route(name):
    if name in _POINTS_LINES:
        return "mesh-points-lines"
    return name if name in ("mesh-layer", "mesh-viewport-index", *_GROUPS) else "mesh"


def reader(name, *, location=0):
    declaration = ""
    value = "gl_FragCoord"
    if name == "mesh-per-primitive-output":
        declaration = f"""#extension GL_EXT_mesh_shader : require
layout(location = {location}) perprimitiveEXT in vec4 attributeColor;"""
        value = "attributeColor"
    elif name == "mesh-primitive-id":
        value = "vec4(gl_FragCoord.xy, float(gl_PrimitiveID), gl_FragCoord.w)"
    elif name not in (
        "mesh",
        "mesh-layer",
        "mesh-cull-primitive",
        "mesh-local-invocation-index",
        "mesh-viewport-index",
        *_GROUPS,
        *_POINTS_LINES,
    ):
        raise ValueError(f"Unexpected mesh probe {name}")
    return f"""#version 460
{declaration}
layout(location = 0) out vec4 observed;
void main() {{
    observed = gl_FrontFacing ? {value} : vec4(-17.0);
}}
"""


def expected(name):
    """The base viewport maps the vertices to (1,1), (4,1), (1,3) in a 4x4 image."""
    if name in ("mesh-cull-primitive", "mesh-local-invocation-index"):
        # The companion must separately produce the three front-facing pixels.
        return [-11, -12, -13, -14] * 16
    # The layer probe draws only in layer one. Viewport one moves the
    # triangle one pixel right and confines writes to the right half.
    pixels = [-11, -12, -13, -14] * 16 if name == "mesh-layer" else []
    left = 2 if name == "mesh-viewport-index" else 1
    # Workgroup ID or payload zero gives a degenerate triangle on both sides.
    # Only the right side also sees group one at (1,1), (5,1), (1,3).
    if name in _GROUPS:
        left = 2
        covered = ((0, 1), (1, 1))
    elif name in _POINTS_LINES:
        # The point lies at (1.25, 1.5), and the line extends to (4.25, 1.5).
        covered = (
            ((0, 1),) if name == "mesh-output-points" else ((0, 1), (1, 1), (2, 1))
        )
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
