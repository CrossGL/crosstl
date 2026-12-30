"""Inspect triangle domain positions before clipping. Each patch produces exactly one triangle.

One control invocation writes all patch levels. The distinct positive levels round up to one segment
under equal spacing, but their original fractions remain visible to the evaluation shader. A geometry
reader puts the resulting positions in three columns of a row indexed by the patch ID.
"""

VERTEX = """#version 450
layout(location = 0) out vec4 supplied;
void main() {
    float i = float(gl_VertexIndex + 1);
    supplied = vec4(i, i*i, 13.0 - 2.0*i, 1.0 + i*i*i);
    gl_Position = vec4(0.0, 0.0, 0.5, 1.0);
}
"""


def control(*, hull_modes=False):
    """HLSL and Slang specify partitioning and triangle winding on the hull stage."""
    # Supply SpacingEqual (1) and VertexOrderCcw (5) on the fixture only.
    layouts = (
        """#extension GL_EXT_spirv_intrinsics : require
spirv_execution_mode(1);
spirv_execution_mode(5);
"""
        if hull_modes
        else ""
    )
    return f"""#version 450
{layouts}layout(vertices = 3) out;
layout(location = 0) in vec4 supplied[];
layout(location = 0) out vec4 position[];
void main() {{
    position[gl_InvocationID] = supplied[gl_InvocationID];
    if (gl_InvocationID == 0) {{
        gl_TessLevelOuter[0] = 0.25;
        gl_TessLevelOuter[1] = 0.5;
        gl_TessLevelOuter[2] = 1.0;
        gl_TessLevelOuter[3] = 0.125;
        gl_TessLevelInner[0] = 0.75;
        gl_TessLevelInner[1] = 0.875;
    }}
}}
"""


def reader(block_members):
    """Match the complete output block of the validated shader (VUID 08746)."""
    declaration = {
        0: "in gl_PerVertex { vec4 gl_Position; } gl_in[];",
        3: (
            "in gl_PerVertex { vec4 gl_Position; float gl_PointSize; float gl_ClipDistance[1]; } gl_in[];"
        ),
        4: "",
    }[block_members]
    return f"""#version 450
layout(triangles) in;
layout(points, max_vertices = 3) out;
{declaration}
out gl_PerVertex {{ vec4 gl_Position; }};
layout(location = 0) flat out vec4 captured;
void main() {{
    for (int i = 0; i < 3; ++i) {{
        captured = gl_in[i].gl_Position;
        gl_Position = vec4(0.5*float(i)-0.75, 0.5*float(gl_PrimitiveIDIn)-0.75, 0.5, 1.0);
        EmitVertex();
        EndPrimitive();
    }}
}}
"""


def expected(*, levels=False, clockwise=False):
    """Predict lavapipe's triangle corner order. Leave the last pixel of every row untouched."""
    pixels = []
    for start in range(1, 13, 3):
        a, b, c = (
            (i, i * i, 13 - 2 * i, 1 + i * i * i) for i in range(start, start + 3)
        )
        if levels:
            base = tuple(x * 0.25 + y * 0.75 for x, y in zip(a, b))
            a, b, c = base, base, tuple(x + y for x, y in zip(base, c))
        pixels.extend((b, c, a) if clockwise else (b, a, c))
        pixels.append((-11, -12, -13, -14))
    return [word for pixel in pixels for word in pixel]
