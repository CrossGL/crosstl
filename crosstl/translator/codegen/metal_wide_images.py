"""Storage images of 64-bit unsigned integers in Metal output: ``texture2d<ulong, access::read_write>``.

Metal 3.1 reads and writes such textures, and ``atomic_min`` and ``atomic_max`` change a texel without telling its old
value. The host gives them the pixel format ``MTLPixelFormatRG32Uint`` and the usage ``MTLTextureUsageShaderAtomic``.
:mod:`~crosstl.translator.semantics.wide_image_atomics` refuses the other atomic operations beforehand.
"""

from __future__ import annotations

__all__ = [
    "WIDE_TEXTURES",
    "is_wide_texture",
    "wide_image_call",
]

WIDE_TEXTURES = {
    f"u64image{shape}": f"texture{family}<ulong, access::read_write>"
    for shape, family in (
        ("1D", "1d"),
        ("1DArray", "1d_array"),
        ("2D", "2d"),
        ("2DArray", "2d_array"),
        ("3D", "3d"),
    )
}
_ATOMICS = {"imageAtomicMin": "atomic_min", "imageAtomicMax": "atomic_max"}


def is_wide_texture(texture_type):
    """Whether the Metal type ``texture_type`` has 64-bit texels."""
    _family, _, arguments = str(texture_type or "").partition("<")
    return arguments.startswith("ulong,")


def wide_image_call(codegen, name, arguments):
    """The Metal of the call ``name`` on an image of 64-bit integers, or ``None`` for any other call."""
    if len(arguments) < 2 or name not in {"imageLoad", "imageStore", *_ATOMICS}:
        return None
    texture_type = codegen.texture_resource_type(arguments[0])
    if not is_wide_texture(texture_type):
        return None
    image = codegen.generate_expression(arguments[0])
    coordinate = codegen.generate_expression(arguments[1])
    # The coordinates are those of the 32-bit texture of the same shape.
    texel, layer = codegen.image_coordinate_expression(
        texture_type.replace("<ulong,", "<uint,"), coordinate
    )
    place = [texel] if layer is None else [texel, layer]
    if name == "imageLoad":
        return f"{image}.read({', '.join(place)})"
    value = codegen.generate_expression_with_expected(arguments[2], "ulong")
    if name == "imageStore":
        lanes = codegen.value_component_count(
            codegen.expression_result_type(arguments[2])
        )
        value = value if lanes == 4 else f"ulong4({value}, 0, 0, 1)"
        return f"{image}.write({', '.join([value, *place])})"
    return f"{image}.{_ATOMICS[name]}({', '.join([*place, value])})"
