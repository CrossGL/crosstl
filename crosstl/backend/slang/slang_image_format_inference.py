"""The storage image format slangc gives a typed storage texture declared without one.

A Slang ``RWTexture2D<T>`` (or any other typed storage texture) without ``[format(...)]`` or
``[[vk::image_format(...)]]`` is not always a texture of unknown format: slangc 2026.20 infers the format from the
element type when it writes SPIR-V, the format a Vulkan image of that type is bound with. ``RWTexture2D<uint>`` is an
``R32ui`` image, ``RWTexture2D<unorm float4>`` an ``Rgba8`` one and ``RWTexture2D<half2>`` an ``Rg16f`` one. The
rules, measured with slangc 2026.20 ``-target spirv`` for every element type it accepts:

* ``unorm`` and ``snorm`` elements, of ``float`` or ``half``, are 8-bit normalized: ``r8``, ``rg8`` and, for three or
  four components, ``rgba8`` (``_snorm`` for ``snorm``).
* ``half`` (``float16_t``) elements are ``r16f``, ``rg16f`` and ``rgba16f``.
* 8-, 16- and 32-bit integer elements are ``r``, ``rg`` and ``rgba`` of their width and signedness (``r32ui``,
  ``rg16i``, ``rgba8ui``); 64-bit ones only as scalars (``r64i``, ``r64ui``).
* ``float`` and ``double`` elements, and three-component ``half`` or integer ones, stay ``Unknown``.

The importer writes that format, so every target declares the image slangc declares.
"""

from __future__ import annotations

import re

from .slang_narrow_arithmetic import slang_narrow_scalar

__all__ = ["slang_inferred_image_format"]

_SCALAR_VECTOR = re.compile(
    r"(?:(?P<modifier>unorm|snorm)\s+)?(?P<scalar>[a-z]+(?:\d+_t)?)(?P<count>[1-4]?)"
)
_GENERIC_VECTOR = re.compile(
    r"(?:(?P<modifier>unorm|snorm)\s+)?vector\s*<\s*(?P<scalar>[a-z]+(?:\d+_t)?)\s*,\s*(?P<count>[1-4])\s*>"
)
_HALF_SCALARS = frozenset({"half", "float16_t"})
_NORMALIZED_SCALARS = frozenset({"float", "half", "float16_t"})
# Integer element scalars: (signed, width). ``slang_narrow_scalar`` names the 8- and 16-bit ones.
_INTEGER_SCALARS = {
    "int": (True, 32),
    "uint": (False, 32),
    "int32_t": (True, 32),
    "uint32_t": (False, 32),
    "int64_t": (True, 64),
    "uint64_t": (False, 64),
}
_NARROW_WIDTHS = {
    "int8_t": (True, 8),
    "uint8_t": (False, 8),
    "int16_t": (True, 16),
    "uint16_t": (False, 16),
}
_CHANNELS = {1: "r", 2: "rg", 4: "rgba"}


def _element_parts(element_type):
    text = " ".join(str(element_type or "").split())
    match = _GENERIC_VECTOR.fullmatch(text) or _SCALAR_VECTOR.fullmatch(text)
    if match is None:
        return None
    return (
        match.group("modifier"),
        match.group("scalar"),
        int(match.group("count") or 1),
    )


def slang_inferred_image_format(element_type):
    """CrossGL ``@format`` name slangc gives a storage texture of ``element_type`` with no format, else ``None``.

    ``None`` means slangc leaves the format ``Unknown`` (or the element type is not one this module knows).
    """
    parts = _element_parts(element_type)
    if parts is None:
        return None
    modifier, scalar, count = parts
    if modifier is not None:
        if scalar not in _NORMALIZED_SCALARS:
            return None
        channels = "rgba" if count >= 3 else _CHANNELS[count]
        return f"{channels}8" + ("_snorm" if modifier == "snorm" else "")
    if count not in _CHANNELS:
        return None
    if scalar in _HALF_SCALARS:
        return f"{_CHANNELS[count]}16f"
    if slang_narrow_scalar(scalar) is not None:
        signed, width = _NARROW_WIDTHS[scalar]
    elif scalar in _INTEGER_SCALARS:
        signed, width = _INTEGER_SCALARS[scalar]
    else:
        return None
    if width == 64 and count != 1:
        return None
    return f"{_CHANNELS[count]}{width}{'i' if signed else 'ui'}"
