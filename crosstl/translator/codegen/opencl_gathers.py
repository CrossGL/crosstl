"""``textureGather`` in OpenCL C output.

OpenCL C has no gather. A generated function reads the four texels at their centers, where a linear filter and a
nearest one give the texel itself, so the sampler still decides what an address outside the image reads. The texels are
those that linear filtering reads (Vulkan 1.3 section 16.5.4), in the order of ``textureGather``: (0, 1), (1, 1), (1, 0)
and (0, 0).
"""

from __future__ import annotations

from .opencl_types import FLOAT, INT, spell

__all__ = ["GATHERS", "gather_function"]

# Each gather and the arguments it has after the coordinate.
GATHERS = {
    "textureGather": ("component",),
    "textureGatherOffset": ("offset", "component"),
}
_ORDER = ((0, 1), (1, 1), (1, 0), (0, 0))


def gather_function(gen, image, component, lane):
    """The name of the function that gathers the ``lane`` (0 to 3) of an ``image`` whose reads give ``component``."""
    key = ("gather", image.name, component.value.kind, lane)
    return gen.require_built_helper(key, lambda: _definition(image, component, lane))


def _definition(image, component, lane):
    layered = image.name == "2d_array"
    scalar = spell(component)
    read = {"float": "read_imagef", "int": "read_imagei", "uint": "read_imageui"}[
        scalar
    ]
    name = f"cgl_gather_{'layer_' if layered else ''}{scalar}_{'xyzw'[lane]}"
    coordinate = spell(FLOAT.with_lanes(4 if layered else 2))
    offset = spell(INT.with_lanes(2))
    lines = [
        f"{scalar}4 {name}(__read_only image{image.name}_t image, sampler_t state, {coordinate} place, {offset} offset) {{",
        "    float2 size = convert_float2(get_image_dim(image));",
        "    float2 corner = floor(place.xy * size - 0.5f) + 0.5f + convert_float2(offset);",
        f"    {scalar}4 texels;",
    ]
    for target, (x, y) in zip("xyzw", _ORDER):
        at = f"(corner + (float2)({x}.0f, {y}.0f)) / size"
        at = f"(float4)({at}, place.z, 0.0f)" if layered else at
        lines.append(
            f"    texels.{target} = {read}(image, state, {at}).{'xyzw'[lane]};"
        )
    return name, "\n".join([*lines, "    return texels;", "}"])
