"""Observe a task shader's payload using a fixed mesh and fragment pipeline."""

_READER = """#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 1) in;
layout(triangles, max_vertices = 4, max_primitives = 2) out;
struct Payload { %(member)s; };
taskPayloadSharedEXT Payload payload;
layout(location = 0) flat out vec2 seen[];
void main() {
    SetMeshOutputsEXT(4, 2);
    // Reserve row two for unexpected inputs. Row three is always a guard.
    float y = 0.5 * float(min(%(first)s, 2u)) - 1.0;
    for (uint i = 0u; i < 4u; ++i) {
        gl_MeshVerticesEXT[i].gl_Position =
            vec4((i & 1u) == 0u ? -1.0 : 1.0, y + 0.5 * float(i >> 1u), 0.5, 1.0);
        seen[i] = vec2(float(%(first)s), %(second)s);
    }
    gl_PrimitiveTriangleIndicesEXT[0] = uvec3(0, 1, 2);
    gl_PrimitiveTriangleIndicesEXT[1] = uvec3(2, 1, 3);
}
"""

MESH = _READER % dict(member="uint value", first="payload.value", second="7.0")
ARRAY_MESH = _READER % dict(
    member="uint values[2]",
    first="payload.values[0]",
    second="float(payload.values[1])",
)

FRAGMENT = """#version 460
layout(location = 0) flat in vec2 seen;
layout(location = 0) out vec4 observed;
void main() {
    observed = vec4(seen, gl_FragCoord.xy);
}
"""


def expected(name):
    """Two scissored draws expose group zero across the row and group one on the right."""
    if name in ("task", "task-workgroup-id"):
        second = 7
    elif name == "task-payload-array":
        second = 2
    elif name == "task-local-invocation-index":
        second = 1
    else:
        raise ValueError(f"Unexpected task probe {name}")
    pixels = []
    for y in range(4):
        for x in range(4):
            lit = y == 1
            if name == "task-workgroup-id":
                lit = y == 0 or (y == 1 and x >= 2)
            pixels.extend(
                (y, second, x + 0.5, y + 0.5) if lit else (-11, -12, -13, -14)
            )
    return pixels
