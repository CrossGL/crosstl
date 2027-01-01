"""Vulkan fixtures for graphics stages with no bound resources."""

import json


# A 4x4 viewport gives exact binary32 pixel-center coordinates (x + 0.5)/4,
# (y + 0.5)/4. The first two triangles face forward and the last two face
# backward. No pixel center lies on an internal triangle edge.
def vertex(
    location=0,
    *,
    variable_w=False,
    conservative_depth=False,
    multisample=False,
    centroid=False,
    scalar=False,
    route="",
):
    """Supply the same UV at the host's requested varying location."""
    # Scale every clip coordinate together. Pixel centers stay fixed, but
    # a smooth UV differs from a non-perspective UV at every sample.
    scale = " * (1.0 + uv.y)" if variable_w else ""
    # The minimum depth written by a DepthGreater probe is 0.3125, below
    # the ordinary raster depth. This fixture keeps the promise at every pixel.
    z = "0.25" if conservative_depth else "0.375"
    # A constant per half of the viewport removes any dependence on where a
    # device interpolates an ordinary (non-sample) input during sample shading.
    varying = (
        "\n    uv = gl_VertexIndex < 6 ? vec2(0.625, 0.25) : vec2(0.125, 0.875);"
        if multisample
        else ""
    )
    # Rasterize only the outer quarter-pixel at each edge. Each touched
    # pixel contains one covered standard sample and an uncovered center.
    # The reader in the second subpass needs the original full-width quads.
    clip = ""
    if centroid:
        if route or multisample or variable_w or conservative_depth:
            raise ValueError("Expected a dedicated centroid fixture")
        clip = """
    if (gl_InstanceIndex == 0)
        uv.x = gl_VertexIndex < 6 ? uv.x * 0.125 : uv.x * 0.125 + 0.875;"""
    extension = ""
    if route:
        if (
            route not in ("layer", "viewport-index")
            or variable_w
            or conservative_depth
            or multisample
        ):
            raise ValueError("Expected a two-layer or two-viewport color draw")
        extension = "\n#extension GL_ARB_shader_viewport_layer_array : require"
        # Every vertex of each triangle selects the same destination. For
        # two viewports, expand each half to span its own local clip space.
        varying = "\n    int side = gl_VertexIndex < 6 ? 0 : 1;"
        if route == "layer":
            varying += "\n    gl_Layer = side;"
        else:
            varying += """
    gl_ViewportIndex = side;
    gl_Position.x = 4.0 * uv.x - 2.0 * float(side) - 1.0;"""
    # A scalar overload receives one smooth channel. The x contribution
    # identifies a column, while y contributes the row number.
    output = "float coefficient" if scalar else "vec2 uv"
    local = "vec2 " if scalar else ""
    if scalar:
        varying += "\n    coefficient = uv.x + 4.0 * uv.y;"
    return f"""#version 450{extension}
layout(location = {location}) out {output};
const ivec2 corners[12] = ivec2[12](
    ivec2(0, 0), ivec2(1, 0), ivec2(0, 1), ivec2(0, 1), ivec2(1, 0), ivec2(1, 1),
    ivec2(1, 0), ivec2(1, 1), ivec2(2, 0), ivec2(2, 0), ivec2(1, 1), ivec2(2, 1));
void main() {{
    {local}uv = vec2(corners[gl_VertexIndex]) * vec2(0.5, 1.0);{clip}
    gl_Position = vec4(uv * 2.0 - 1.0, {z}, 1.0){scale};{varying}
}}
"""


def helper_vertex(location=0):
    """Cover a three-pixel strip along each axis at the specified UV location."""
    return f"""#version 450
layout(location = {location}) out vec2 uv;
void main() {{
    // Cover (0, 0..2) and (1..3, 3). The other triangles are degenerate.
    int i = gl_VertexIndex % 3;
    vec2 p = vec2(i == 1 ? 0.875 : 0.375, i == 2 ? 4.0 : 0.0);
    bool flip = gl_VertexIndex >= 3;
    uv = vec2(flip ? 0.75 : 0.25, p.y - 1.5);
    if (flip) p = p.yx + vec2(1.0, 3.0);
    if (gl_VertexIndex >= 6) p = vec2(-1.0);
    gl_Position = vec4(p * 0.5 - 1.0, 0.375, 1.0);
}}
"""


def point_vertex(location=0):
    """Cover the 4x4 viewport with one point and a separate, constant UV varying."""
    return f"""#version 450
layout(location = {location}) out vec2 uv;
void main() {{
    uv = vec2(0.625, 0.25);
    gl_Position = vec4(0.0, 0.0, 0.375, 1.0);
    gl_PointSize = 4.0;
}}
"""


# The geometry stage replaces each input point by a triangle covering
# the scissor. Its flat output preserves the original clip coordinates,
# without a perspective divide or any dependence on the point's location.
def capture_geometry(*, block_members, extra=""):
    """Match the built-in interface of the validated vertex module."""
    field = {
        "": "",
        "point-size": "gl_PointSize",
        "clip-distance": "gl_ClipDistance[0]",
        "cull-distance": "gl_CullDistance[0]",
    }[extra]
    # With separate position and scalar outputs, declare just the two
    # corresponding inputs. A clip or cull distance is an array of length one.
    member = f" float {field.replace('[0]', '[1]')};" if field else ""
    output = "layout(location = 1) flat out float measured;" if field else ""
    measure = f"measured = gl_in[0].{field};" if field else ""
    # A block must match even its unused members (VUID 08746). GLSL 330
    # predates CullDistance, while GLSL 450 includes it by default.
    declaration = {
        0: f"in gl_PerVertex {{ vec4 gl_Position;{member} }} gl_in[];",
        3: (
            "in gl_PerVertex { vec4 gl_Position; float gl_PointSize; float gl_ClipDistance[1]; } gl_in[];"
        ),
        4: "",
    }[block_members]
    return f"""#version 450
layout(points) in;
layout(triangle_strip, max_vertices = 3) out;
{declaration}
out gl_PerVertex {{ vec4 gl_Position; }};
layout(location = 0) flat out vec4 captured;
{output}
void main() {{
    for (int i = 0; i < 3; ++i) {{
        captured = gl_in[0].gl_Position;
        {measure}
        gl_Position = vec4(i == 1 ? 3.0 : -1.0, i == 2 ? 3.0 : -1.0, 0.0, 1.0);
        EmitVertex();
    }}
    EndPrimitive();
}}
"""


CAPTURE_EXTRA_FRAGMENT = """#version 450
layout(location = 0) flat in vec4 captured;
layout(location = 1) flat in float measured;
layout(location = 0) out vec4 color;
void main() {
    color = gl_FragCoord.y < 2.0 ? captured : vec4(measured, -3.0, -5.0, -7.0);
}
"""


CAPTURE_FRAGMENT = """#version 450
layout(location = 0) flat in vec4 captured;
layout(location = 0) out vec4 color;
void main() {
    color = captured;
}
"""


# Load samples into distinct locations without an averaging resolve.
SAMPLE_READER = """#version 450
layout(input_attachment_index = 0, set = 0, binding = 0) uniform subpassInputMS image;
layout(location = 0) out vec4 sample0;
layout(location = 1) out vec4 sample1;
layout(location = 2) out vec4 sample2;
layout(location = 3) out vec4 sample3;
void main() {
    sample0 = subpassLoad(image, 0);
    sample1 = subpassLoad(image, 1);
    sample2 = subpassLoad(image, 2);
    sample3 = subpassLoad(image, 3);
}
"""


def stage(
    directory,
    runtime,
    vertex,
    fragment,
    entry,
    colors,
    *,
    vulkan_memory_model=False,
    geometry_shader=False,
    depth=False,
    point=False,
    sample_reader=None,
    standard_samples=False,
    route="",
    capture=None,
    geometry=None,
    evaluation=None,
    mesh=None,
    task=None,
    draw_parameters=False,
):
    """Stage validated modules. Entry names the probe stage, all fixed stages use main."""
    if runtime.adapter != "vulkan":
        raise ValueError("A Vulkan draw requires a Vulkan runtime")
    directory.mkdir(parents=True)
    job = directory / "execute.json"
    job.write_text(
        json.dumps(
            dict(
                operation="execute",
                adapter="vulkan_draw",
                runtime=runtime.id,
                expect=runtime.expect,
                directory=str(directory),
                vertex=str(vertex) if vertex is not None else None,
                mesh=str(mesh) if mesh is not None else None,
                task=str(task) if task is not None else None,
                binary=str(fragment),
                entry=entry,
                colors=colors,
                vulkan_memory_model=vulkan_memory_model,
                geometry_shader=geometry_shader,
                depth=depth,
                point=point,
                sample_reader=str(sample_reader) if sample_reader is not None else None,
                standard_samples=standard_samples,
                route=route,
                capture=str(capture) if capture is not None else None,
                geometry=str(geometry) if geometry is not None else None,
                evaluation=(
                    [str(path) for path in evaluation]
                    if evaluation is not None
                    else None
                ),
                draw_parameters=draw_parameters,
            )
        )
    )
    return job
