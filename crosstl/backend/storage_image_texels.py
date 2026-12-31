"""CrossGL format and texel metadata for HLSL, Slang and Metal storage images.

A typed UAV such as ``RWTexture2D<unorm float4>`` declares its texel type, and
the view bound at run time decides its format. Unless the source names the
format (DXC's ``[[vk::image_format(...)]]``, Slang's ``[format(...)]``), the
importers write ``@format(unknown)`` and keep the texel type in
``@texel(...)`` whenever it is not the four-component default, so that HLSL
and Slang output declare the original texel type again: it decides how many
components a load returns and a store writes, which typed loads the device has
to support, and whether the image can be an atomic's target.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

from crosstl.translator.codegen.hlsl_image_formats import NORMALIZED_FORMAT_MODIFIERS
from crosstl.translator.codegen.image_access_contracts import (
    SUPPORTED_IMAGE_FORMATS,
    image_format_channel_count,
    image_format_component_kind,
)
from crosstl.translator.diagnostics import CODE_PREFIX, TranslationDiagnostic

__all__ = [
    "IMAGE_FORMAT_ATTRIBUTES",
    "StorageImageFormats",
    "StorageImageFormatError",
    "crossgl_image_format",
    "storage_image_element_type",
    "texel_attribute_arguments",
]

# Source attributes that name a storage image's format: DXC and Slang read
# ``vk::image_format``, and Slang also reads ``format``.
IMAGE_FORMAT_ATTRIBUTES = frozenset({"vk::image_format", "format"})

# DXC's ``vk::image_format`` spellings of the packed formats.
_DXC_PACKED_FORMATS = {
    "rgb10a2": "rgb10_a2",
    "rgb10a2ui": "rgb10_a2ui",
    "r11g11b10f": "r11f_g11f_b10f",
}

_TEXEL_SCALARS = {
    "float": ("float", "vec"),
    "int": ("int", "ivec"),
    "uint": ("uint", "uvec"),
    "dword": ("uint", "uvec"),
}

_TEXEL_TYPE = re.compile(
    r"(?:(?P<modifier>unorm|snorm)\s*)?(?P<scalar>float|int|uint|dword)(?P<count>[1-4]?)"
)
_TEXEL_VECTOR = re.compile(
    r"(?:(?P<modifier>unorm|snorm)\s*)?vector\s*<\s*(?P<scalar>float|int|uint|dword)"
    r"\s*,\s*(?P<count>[1-4])\s*>"
)


def crossgl_image_format(name):
    """CrossGL spelling of a source format name, ``unknown``, or ``None``.

    Slang spells formats as GLSL does (``rg8_snorm``); DXC writes the signed
    normalized ones without the underscore (``rg8snorm``). ``None`` means
    CrossGL has no such storage image format.
    """
    text = str(name).strip().strip('"').strip().lower()
    if text == "unknown" or text in SUPPORTED_IMAGE_FORMATS:
        return text
    if text in _DXC_PACKED_FORMATS:
        return _DXC_PACKED_FORMATS[text]
    if text.endswith("snorm") and not text.endswith("_snorm"):
        candidate = f"{text[: -len('snorm')]}_snorm"
        if candidate in SUPPORTED_IMAGE_FORMATS:
            return candidate
    return None


def storage_image_element_type(type_name):
    """The element type in the angle brackets of ``RWTexture2D<...>``, or ``None``.

    The sample count of ``RWTexture2DMS<float4, 4>`` is not a part of it.
    """
    text = str(type_name or "")
    start = text.find("<")
    end = text.rfind(">")
    if start < 0 or end <= start:
        return None
    depth = 0
    for position in range(start + 1, end):
        character = text[position]
        depth += (character == "<") - (character == ">")
        if character == "," and depth == 0:
            end = position
            break
    return text[start + 1 : end].strip()


def texel_attribute_arguments(element_type):
    """``@texel`` arguments for a storage image's element type, or ``None``.

    ``None`` stands for the four-component default and for element types
    CrossGL has no ``@texel`` spelling for, such as ``half4``.
    """
    text = " ".join(str(element_type or "").split())
    match = _TEXEL_TYPE.fullmatch(text) or _TEXEL_VECTOR.fullmatch(text)
    if match is None:
        return None
    modifier = match.group("modifier")
    kind, prefix = _TEXEL_SCALARS[match.group("scalar")]
    count = int(match.group("count") or 1)
    if modifier is not None and kind != "float":
        return None
    if count == 4 and modifier is None:
        return None
    texel = kind if count == 1 else f"{prefix}{count}"
    return f"{modifier}, {texel}" if modifier else texel


class StorageImageFormatError(TranslationDiagnostic):
    """An invalid or contradictory host storage image binding."""

    code = CODE_PREFIX + "storage-image-format"


class StorageImageFormats:
    """Formats of the views the host binds, keyed by source declaration name.

    The shader can give a value type without fixing a pixel format. A Metal
    write of a uint4, for instance, can be to either R32Uint or RGBA32Uint.
    Refuse misspellings instead of silently using another storage layout.
    """

    def __init__(self, formats):
        if not isinstance(formats, Mapping):
            raise StorageImageFormatError(
                "storage_image_formats must map resource names to formats"
            )
        self.formats = {}
        for name, value in formats.items():
            if not isinstance(name, str) or not name.strip():
                raise StorageImageFormatError(
                    "storage_image_formats requires nonempty resource names"
                )
            fmt = value.strip().lower() if isinstance(value, str) else None
            if fmt not in SUPPORTED_IMAGE_FORMATS:
                raise StorageImageFormatError(
                    f"Unknown storage image format {value!r} for '{name}'"
                )
            self.formats[name] = fmt
        self.used = set()

    def render(self, importer, ast):
        """Check the names against this translation, even for a reused importer."""
        self.used.clear()
        result = importer.refusals.run(importer.render_program, ast)
        missing = self.formats.keys() - self.used
        if missing:
            raise StorageImageFormatError(
                "No storage image declaration for " + ", ".join(sorted(missing))
            )
        return result

    def metal(self, name, scalar):
        return self.by_component(name, scalar)

    def by_component(self, name, scalar):
        """Metal and OpenCL C can write vectors to single-channel views."""
        fmt = self.formats.get(name)
        if fmt is None:
            return None
        kind = "float" if scalar == "half" else scalar
        if image_format_component_kind(fmt) != kind:
            raise StorageImageFormatError(
                f"'{name}' uses {scalar} texels, incompatible with {fmt}"
            )
        self.used.add(name)
        return fmt

    def hlsl(self, name, element, declared=None):
        fmt = self.formats.get(name)
        if fmt is None:
            return declared
        if declared and fmt != declared:
            raise StorageImageFormatError(
                f"'{name}' declares {declared}, incompatible with {fmt}"
            )
        text = " ".join(str(element or "").split())
        match = _TEXEL_TYPE.fullmatch(text) or _TEXEL_VECTOR.fullmatch(text)
        if (
            not match
            or _TEXEL_SCALARS[match["scalar"]][0] != image_format_component_kind(fmt)
            or int(match["count"] or 1) != image_format_channel_count(fmt)
            or (
                match["modifier"]
                and match["modifier"] != NORMALIZED_FORMAT_MODIFIERS.get(fmt)
            )
        ):
            raise StorageImageFormatError(
                f"'{name}' uses {text} texels, incompatible with {fmt}"
            )
        self.used.add(name)
        return fmt
