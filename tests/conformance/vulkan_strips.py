"""Render one two-vertex line or three-vertex triangle in each 2 × 2 quadrant."""

from __future__ import annotations


def vertex(*, triangle):
    """Supply four first corners in clip space, one per input point.

    Triangles extend 1.75 pixels from x + .25, y + .25. The diagonal
    x + y = 2.25 stays clear of every pixel center. Horizontal lines
    extend two pixels, with the endpoints between sample centers.
    """
    x, y = (0.25, 0.25) if triangle else (0.0, 0.5)
    return f"""#version 450
layout(location = 0) out vec4 position;
void main() {{
    int i = gl_VertexIndex;
    float x = float(i & 1) + {x*.5} - 1.0;
    float y = float(i >> 1) + {y*.5} - 1.0;
    position = vec4(x, y, float(i+1) * 0.125, 1.0);
    gl_Position = vec4(0.0, 0.0, 0.5, 1.0);
}}
"""


FRAGMENT = """#version 450
layout(location = 0) out vec4 color;
void main() {
    color = vec4(gl_FragCoord.xyz, gl_FrontFacing ? gl_FragCoord.w : -gl_FragCoord.w);
}
"""


def expected(*, triangle, visible, feedback=False):
    """The four triangle diagonals leave the bottom-right sample clear."""
    if feedback:
        # The original vertices share their projected position but have
        # distinct clip coordinates. Check each stream element and the tail.
        values = []
        for index in range(4):
            x = index % 2 - 1 + (0.125 if triangle else 0)
            y = index // 2 - 1 + (0.125 if triangle else 0.25)
            for scale in range(1, 4 if triangle else 3):
                values.extend((scale * x, scale * y, scale * (index + 1) / 8, scale))
        return values + [-99.0] * (64 - len(values))
    if not visible:
        return [-11.0, -12.0, -13.0, -14.0] * 16
    pixels = []
    for y in range(4):
        for x in range(4):
            quadrant = 2 * (y // 2) + x // 2
            if y % 2 == 0 or (triangle and x % 2 == 0):
                pixels.extend((x + 0.5, y + 0.5, (quadrant + 1) / 8, 1.0))
            else:
                pixels.extend((-11.0, -12.0, -13.0, -14.0))
    return pixels


def emissions(*, lines, feedback):
    """Two distinct points or two disjoint lines per quadrant, including untouched words."""
    if feedback:
        positions = []
        for index in range(4):
            x, y = index % 2 - 1, index // 2 - 0.75
            z = (index + 1) / 8
            if lines:
                positions.extend((x, y, z, 1.0, x + 1, y, z, 1.0))
                positions.extend(
                    (x + 0.5, y + 0.5, z + 0.25, 1.0, x + 1, y + 0.5, z + 0.25, 1.0)
                )
            else:
                positions.extend((x + 0.25, y, z, 1.0, x + 0.75, y, z + 0.25, 1.0))
        return positions + [-99.0] * (64 - len(positions))
    pixels = []
    for y in range(4):
        for x in range(4):
            if y % 2 and (not lines or x % 2 == 0):
                pixels.extend((-11.0, -12.0, -13.0, -14.0))
                continue
            quadrant = 2 * (y // 2) + x // 2
            second = y % 2 if lines else x % 2
            pixels.extend((x + 0.5, y + 0.5, (quadrant + 1) / 8 + second / 4, 1.0))
    return pixels
