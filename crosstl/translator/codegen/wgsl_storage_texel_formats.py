"""The texel format of a WGSL storage texture.

A WGSL storage texture type names its texel format, ``texture_storage_2d<rgba8unorm, write>`` (WGSL section 6.5.5,
storage texture types), and WGSL has no unknown format. A CrossGL storage image either names its format, as
``@rgba8`` or ``@format(rgba8)``, or leaves it to the bound view, as ``@format(unknown)`` or no format at all, which
is how an HLSL typed UAV, a Slang ``RWTexture2D<T>``, a Metal texture or an unformatted GLSL image arrives. An image
of unknown format here takes the 32-bit format of its texel type, as slangc writes for WGSL: ``float4`` is
``rgba32float``, ``uint`` is ``r32uint`` and ``int2`` is ``rg32sint``. A 32-bit channel holds every value a narrower
view of the same component kind holds, and a three-component texel takes the four-component format because WGSL has
no three-channel storage format. ``@texel(unorm, T)`` and ``@texel(snorm, T)`` leave the channel width to the view, so
WGSL output refuses them, as it does a texel type with no 32-bit channel format.
"""

from ..refusals import WGSLRefusal
from .hlsl_image_formats import CROSSGL_TEXEL_TYPES, TEXEL_MODIFIERS, texel_attribute
from .image_access_contracts import explicit_image_format

# The WGSL texel format of each CrossGL image format (WGSL section 6.5.1, texel formats).
WGSL_STORAGE_TEXEL_FORMATS = {
    "r8": "r8unorm",
    "r8_snorm": "r8snorm",
    "r8i": "r8sint",
    "r8ui": "r8uint",
    "r16": "r16unorm",
    "r16_snorm": "r16snorm",
    "r16f": "r16float",
    "r16i": "r16sint",
    "r16ui": "r16uint",
    "r32f": "r32float",
    "r32i": "r32sint",
    "r32ui": "r32uint",
    "r64ui": "r64uint",
    "rg8": "rg8unorm",
    "rg8_snorm": "rg8snorm",
    "rg8i": "rg8sint",
    "rg8ui": "rg8uint",
    "rg16": "rg16unorm",
    "rg16_snorm": "rg16snorm",
    "rg16f": "rg16float",
    "rg16i": "rg16sint",
    "rg16ui": "rg16uint",
    "rg32f": "rg32float",
    "rg32i": "rg32sint",
    "rg32ui": "rg32uint",
    "rgba8": "rgba8unorm",
    "rgba8_snorm": "rgba8snorm",
    "rgba8i": "rgba8sint",
    "rgba8ui": "rgba8uint",
    "rgba16": "rgba16unorm",
    "rgba16_snorm": "rgba16snorm",
    "rgba16f": "rgba16float",
    "rgba16i": "rgba16sint",
    "rgba16ui": "rgba16uint",
    "rgba32f": "rgba32float",
    "rgba32i": "rgba32sint",
    "rgba32ui": "rgba32uint",
    "rgb10_a2": "rgb10a2unorm",
    "rgb10_a2ui": "rgb10a2uint",
    "r11f_g11f_b10f": "rg11b10ufloat",
}

_CHANNELS = {1: "r", 2: "rg", 3: "rgba", 4: "rgba"}
_SUFFIXES = {"float": "float", "int": "sint", "uint": "uint"}
# The component type of the texel ``textureLoad`` returns and ``textureStore`` takes, by component kind.
WGSL_TEXEL_COMPONENTS = {"float": "f32", "int": "i32", "uint": "u32"}


def image_component_kind(type_name):
    """``float``, ``int`` or ``uint``: the component kind of a lower-case CrossGL image type name."""
    if type_name.startswith("iimage"):
        return "int"
    if type_name.startswith(("uimage", "u64image")):
        return "uint"
    return "float"


def _format_component_kind(wgsl_format):
    if wgsl_format.endswith("uint"):
        return "uint"
    if wgsl_format.endswith("sint"):
        return "int"
    return "float"


def full_width_texel_format(kind, components):
    """The 32-bit WGSL texel format of a texel with ``components`` components of ``kind``."""
    return f"{_CHANNELS[components]}32{_SUFFIXES[kind]}"


def _declared_texel(node, name, attribute_value_to_string):
    """The ``(kind, components)`` an ``@texel`` attribute declares, or ``None`` without one."""
    attribute = texel_attribute(node)
    if attribute is None:
        return None
    arguments = [
        str(attribute_value_to_string(argument)).strip()
        for argument in getattr(attribute, "arguments", None) or []
    ]
    spelled = f"@texel({', '.join(arguments)})"
    if len(arguments) == 2 and arguments[0] in TEXEL_MODIFIERS:
        raise WGSLRefusal(
            f"WGSL target requires storage image resource {name} to name its texel "
            f"format: {spelled} leaves the channel width to the bound view, and a WGSL "
            "storage texture declares one texel format (WGSL section 6.5.5)"
        )
    shape = CROSSGL_TEXEL_TYPES.get(arguments[0]) if len(arguments) == 1 else None
    if shape is None:
        raise WGSLRefusal(
            f"WGSL target requires storage image resource {name} to name its texel "
            f"format: {spelled} names no 32-bit scalar or vector texel type, and a WGSL "
            "storage texture declares one texel format (WGSL section 6.5.5)"
        )
    return shape


def storage_texel_format(node, type_name, attribute_value_to_string):
    """The WGSL texel format of the storage image ``node`` of lower-case CrossGL type ``type_name``.

    ``node`` is the declaration, or ``None`` for a bare type, which has no format of its own.
    """
    name = getattr(node, "name", None) or "storage texture"
    if type_name.startswith("u64image"):
        return "r64uint"
    image_kind = image_component_kind(type_name)
    image_format = explicit_image_format(
        node, attribute_value_to_string, WGSL_STORAGE_TEXEL_FORMATS
    )
    if image_format is not None:
        wgsl_format = WGSL_STORAGE_TEXEL_FORMATS[image_format]
        if _format_component_kind(wgsl_format) != image_kind:
            raise WGSLRefusal(
                f"WGSL target cannot declare storage image resource {name}: its format "
                f"{image_format} holds {_format_component_kind(wgsl_format)} texels, but "
                f"{type_name} holds {image_kind} texels"
            )
        return wgsl_format
    texel = _declared_texel(node, name, attribute_value_to_string)
    if texel is None:
        return full_width_texel_format(image_kind, 4)
    kind, components = texel
    if kind != image_kind:
        raise WGSLRefusal(
            f"WGSL target cannot declare storage image resource {name}: its @texel "
            f"type holds {kind} components, but {type_name} holds {image_kind} texels"
        )
    return full_width_texel_format(kind, components)
