"""Draw four independent primitives and recover the position of each emitted point.

The geometry probe doubles the lone point or adds the selected corners (including adjacency vertices).
Each selected subset's weights sum to 64 after that operation, and its offsets cancel. Swapping in a
different vertex changes W or shifts the point. The fragment shader records the position within the pixel,
depth and reciprocal W so even a homogeneous scale or a subpixel move changes the readback.
"""

# Per-vertex weights in units of 1/32 and offsets in units of 1/128. All coordinates are binary fractions.
TOPOLOGIES = {
    "points": ((32,), (0,)),
    "invocations": ((32,), (0,)),
    "lines": ((16, 48), (-3, 3)),
    "triangles": ((8, 16, 40), (-7, 2, 5)),
    "lines-adjacency": ((1, 8, 16, 40), (13, -7, 2, 5)),
    "triangles-adjacency": ((8, 1, 16, 2, 4, 40), (-7, 13, 2, -11, 17, 5)),
}
_PIXELS = ((0, 2), (1, 0), (2, 3), (3, 1))


def positions(topology):
    """Four independent primitives, each with distinct corner weights and shifts."""
    weights, shifts = TOPOLOGIES[topology]
    for i, (x, y) in enumerate(_PIXELS):
        for weight, shift in zip(weights, shifts):
            scale = weight * (1 << i) / 32
            offset = shift / 128
            yield (
                (x * 0.5 - 0.75) * scale + offset,
                (y * 0.5 - 0.75) * scale - 2 * offset,
                (i + 1) * scale / 8 + 3 * offset,
                scale,
            )


def vertex(topology):
    """Supply a vec4 per vertex at location zero, distinct from the vertex stage's built-in position."""
    vertices = [
        "vec4(" + ", ".join(map(str, position)) + ")"
        for position in positions(topology)
    ]
    data = ",\n    ".join(vertices)
    return f"""#version 450
layout(location = 0) out vec4 position;
const vec4 values[] = vec4[](
    {data});
void main() {{
    position = values[gl_VertexIndex];
    gl_Position = vec4(0.0, 0.0, 0.5, 1.0);
}}
"""


FRAGMENT = """#version 450
layout(location = 0) out vec4 color;
void main() {
    color = vec4(gl_PointCoord, gl_FragCoord.zw);
}
"""


def expected(topology="points"):
    """The complete RGBA32F readback, including all twelve untouched pixels."""
    pixels = [(-11.0, -12.0, -13.0, -14.0)] * 16
    for i, (x, y) in enumerate(_PIXELS):
        index = 4 * y + x
        point = (0.5, 0.5, (i + 1) / 8, 1 / (2 << i))
        if topology == "invocations":
            # Vulkan orders geometry primitives by increasing invocation ID.
            # The first point has half the clip W of the second. Each alpha
            # is exactly its reciprocal W and weights the previous color.
            first = (*point[:3], point[3] * 2)
            point = tuple(
                second + point[3] * (initial + first[3] * clear)
                for second, initial, clear in zip(point, first, pixels[index])
            )
        pixels[index] = point
    return [word for pixel in pixels for word in pixel]


def streams(*, feedback=False):
    """Four rasterized points, or two lists of four positions plus untouched guards."""
    pixels = [(-11.0, -12.0, -13.0, -14.0)] * 16
    captures = [-99.0] * 64
    for i, pixel in enumerate((8, 1, 14, 7)):
        w = 1 << i
        depth = (i + 1) / 8
        pixels[pixel] = (0.5, 0.5, depth, 1 / w)
        x = (pixel % 4) * 0.5 - 0.75
        y = (pixel // 4) * 0.5 - 0.75
        for stream, scale in enumerate((w, 2 * w)):
            offset = 32 * stream + 4 * i
            captures[offset : offset + 4] = (x * scale, y * scale, depth * scale, scale)
    return captures if feedback else [word for rgba in pixels for word in rgba]
