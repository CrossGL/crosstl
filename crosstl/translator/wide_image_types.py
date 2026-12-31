"""Storage images of 64-bit integers: ``u64image2D`` and its relatives of GL_EXT_shader_image_int64.

Their texels hold one 64-bit integer, in the format ``r64ui`` or ``r64i``. ``imageLoad`` returns a ``u64vec4`` or
``i64vec4`` as with other integer images, and the atomic operations take and return ``uint64_t`` or ``int64_t``.
"""

from __future__ import annotations

import re

__all__ = [
    "STORAGE_IMAGE_PREFIXES",
    "WIDE_FORMAT_SCALARS",
    "WIDE_IMAGE_FORMATS",
    "WIDE_IMAGE_SCALARS",
    "WIDE_IMAGE_TYPES",
    "image_format_has_other_width",
    "narrow_image_name",
    "wide_element_kind",
    "wide_image_kind",
    "wide_image_type",
]

# How the names of GLSL's storage images begin.
STORAGE_IMAGE_PREFIXES = ("image", "iimage", "uimage", "i64image", "u64image")
_SHAPES = ("1D", "1DArray", "2D", "2DArray", "3D", "Cube", "CubeArray", "Buffer")
WIDE_IMAGE_TYPES = frozenset(
    f"{kind}image{shape}" for kind in ("i64", "u64") for shape in _SHAPES
)
WIDE_IMAGE_FORMATS = {"i64": "r64i", "u64": "r64ui"}
WIDE_IMAGE_SCALARS = {"i64": "int64_t", "u64": "uint64_t"}
WIDE_FORMAT_SCALARS = {
    WIDE_IMAGE_FORMATS[kind]: scalar for kind, scalar in WIDE_IMAGE_SCALARS.items()
}
_KIND = re.compile(r"([iu]64)image\w+")


_ELEMENTS = {
    **dict.fromkeys(("int64", "int64_t", "long", "i64"), "i64"),
    **dict.fromkeys(("uint64", "uint64_t", "ulong", "u64"), "u64"),
}


def wide_image_type(image_type, element):
    """``u64image2D`` for ``image2D`` with the scalar element ``uint64_t``; ``None`` for narrower elements."""
    kind = wide_element_kind(element)
    return f"{kind}{image_type}" if kind else None


def narrow_image_name(type_name):
    """The 32-bit image of the same shape: ``uimage2D`` for ``u64image2D``; other names as they are."""
    name = str(type_name or "")
    return name.replace("64", "", 1) if name in WIDE_IMAGE_TYPES else type_name


def wide_element_kind(element):
    """``i64`` or ``u64`` for the name of a scalar 64-bit integer type, else ``None``."""
    return _ELEMENTS.get(str(element or ""))


def wide_image_kind(type_name):
    """``i64`` or ``u64`` for an image of 64-bit integers, else ``None``."""
    match = _KIND.match(str(type_name or ""))
    return match[1] if match else None


def image_format_has_other_width(type_name, image_format):
    """Whether one of an image name and its format holds 64-bit integers and the other does not.

    Only GLSL's names say how wide the texels are: ``uimage2D`` holds 32 bits, ``RWTexture2D`` may hold any.
    """
    name = str(type_name or "")
    if not name.startswith(STORAGE_IMAGE_PREFIXES):
        return False
    kind = wide_image_kind(name)
    wide = image_format in WIDE_FORMAT_SCALARS
    return wide if kind is None else image_format != WIDE_IMAGE_FORMATS[kind]
