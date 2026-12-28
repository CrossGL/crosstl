"""A two-quad Vulkan fixture for fragment stages with no bound resources."""

import json


# A 4x4 viewport gives exact binary32 pixel-center coordinates (x + 0.5)/4,
# (y + 0.5)/4. The first two triangles face forward and the last two face
# backward. No pixel center lies on an internal triangle edge.
def vertex(location=0, *, variable_w=False):
    """Supply the same UV at the host's requested varying location."""
    # Scale every clip coordinate together. Pixel centers stay fixed, but
    # a smooth UV differs from a non-perspective UV at every sample.
    scale = " * (1.0 + uv.y)" if variable_w else ""
    return f"""#version 450
layout(location = {location}) out vec2 uv;
const ivec2 corners[12] = ivec2[12](
    ivec2(0, 0), ivec2(1, 0), ivec2(0, 1), ivec2(0, 1), ivec2(1, 0), ivec2(1, 1),
    ivec2(1, 0), ivec2(1, 1), ivec2(2, 0), ivec2(2, 0), ivec2(1, 1), ivec2(2, 1));
void main() {{
    uv = vec2(corners[gl_VertexIndex]) * vec2(0.5, 1.0);
    gl_Position = vec4(uv * 2.0 - 1.0, 0.375, 1.0){scale};
}}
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
):
    """Stage two validated modules for a fresh draw in the isolated Vulkan worker."""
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
                vertex=str(vertex),
                binary=str(fragment),
                entry=entry,
                colors=colors,
                vulkan_memory_model=vulkan_memory_model,
                geometry_shader=geometry_shader,
            )
        )
    )
    return job
