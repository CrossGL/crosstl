"""Slang's sampled textures and combined samplers as CrossGL's: texel types, clamps and residency.

* A texture of integer texels is ``itexture2D`` or ``utexture2D``; ``Texture2D<uint>`` was read as a texture of floats.
* A read of ``Texture2D<float2>`` returns two components, where every CrossGL read but a comparison returns four, so
  the read gets the swizzle of the texel's components.
* A typed ``Buffer`` is a texel buffer, ``samplerBuffer``.
* ``texture[location]`` and ``texture[location, sample]`` are ``texelFetch``.
* The ``clamp`` operand after an offset is CrossGL's ``texture*Clamp`` family
  (:mod:`crosstl.translator.codegen.texture_lod_clamp`).
* The last operand, ``out uint status``, is a residency query (:mod:`crosstl.translator.codegen.texture_residency`):
  ``(status = uint(textureResidency(read, texel)), texel)``, with ``texel`` a local declared at the top of the
  function, as the HLSL importer writes it.
"""

from __future__ import annotations

import copy
import re

from ...translator.codegen.texture_lod_clamp import split_call_text
from ...translator.codegen.texture_residency import (
    TEXTURE_RESIDENCY_OPERATION,
    TEXTURE_RESIDENCY_READS,
    TEXTURE_RESIDENT_OPERATION,
)
from .SlangAst import ParenthesizedCommaNode

__all__ = [
    "clamped_sample_parts",
    "crossgl_resident_call",
    "load_operands",
    "narrowed_texel",
    "sampled_texture_type",
    "status_read",
    "status_texel_declarations",
    "texel_subscript",
]

_ELEMENT = re.compile(
    r"(?P<scalar>[A-Za-z]\w*?(?:\d+_t)?)(?P<lanes>[1-4])?"
    r"|vector\s*<\s*(?P<vector>\w+)\s*,\s*(?P<count>[1-4])\s*>"
)
_KINDS = {
    **dict.fromkeys(("int", "int32_t", "int16_t", "int8_t", "min16int"), "i"),
    **dict.fromkeys(("uint", "uint32_t", "uint16_t", "uint8_t"), "u"),
    **dict.fromkeys(("dword", "min16uint"), "u"),
    **dict.fromkeys(("float", "half", "float16_t", "float32_t", "min16float"), ""),
}
# The operands after the coordinate of each method's overload with a status, the status included.
_STATUS_OPERANDS = {
    "Sample": {3},
    "SampleBias": {4},
    "SampleGrad": {5},
    "SampleLevel": {3},
    "SampleCmp": {4},
    "SampleCmpLevel": {4},
    "SampleCmpLevelZero": {3},
    "SampleCmpGrad": {5},
    "Gather": {2, 5},
    "GatherRed": {2, 5},
    "GatherGreen": {2, 5},
    "GatherBlue": {2, 5},
    "GatherAlpha": {2, 5},
    "GatherCmp": {3, 6},
    "GatherCmpRed": {3, 6},
}


def _element(codegen, resource_type):
    """``(prefix, components)`` of a texture type's texels, or ``None`` for an element that is no such vector."""
    arguments = codegen.generic_type_arguments(resource_type or "")
    if not arguments:
        return "", 4
    match = _ELEMENT.fullmatch(arguments[0].strip())
    if match is None:
        return None
    kind = _KINDS.get(match["vector"] or match["scalar"])
    if kind is None:
        return None
    return kind, int(match["count"] or match["lanes"] or 1)


def sampled_texture_type(codegen, slang_type, base_type):
    """``utexture2D``, ``isampler2DArray`` and the like for a sampled texture of integers, else ``None``."""
    if base_type not in codegen.SAMPLEABLE_RESOURCE_TYPES or base_type.endswith(
        "Shadow"
    ):
        return None
    element = _element(codegen, slang_type)
    if element is None or not element[0]:
        return None
    return element[0] + codegen.type_map[base_type]


def _narrowing(codegen, resource_type, callee):
    if "Compare" in callee or "Gather" in callee:
        return ""
    element = _element(codegen, resource_type)
    return "" if element is None or element[1] == 4 else "." + "xyz"[: element[1]]


def narrowed_texel(codegen, resource_type, callee, text):
    """The read ``text`` with the components of the texture's texel type."""
    return text + _narrowing(codegen, resource_type, callee)


def load_operands(codegen, location, coordinate_rank, vector_type, is_main=False):
    """``[coordinate, level]`` of ``Load``'s one location vector, whatever expression gives it."""
    text = codegen.generate_expression(location, is_main)
    if vector_type not in (f"int{coordinate_rank + 1}", f"uint{coordinate_rank + 1}"):
        text = f"ivec{coordinate_rank + 1}({text})"
    components = "xyzw"
    return [
        f"({text}).{components[:coordinate_rank]}",
        f"({text}).{components[coordinate_rank]}",
    ]


def clamped_sample_parts(method, prefix, coordinate, operands):
    """The CrossGL call of a sample whose offset is followed by a level clamp, or ``None``."""
    if method == "Sample" and len(operands) == 2:
        offset, clamp = operands
        return "textureOffsetClamp", [*prefix, coordinate, offset, clamp]
    if method == "SampleBias" and len(operands) == 3:
        bias, offset, clamp = operands
        return "textureOffsetClamp", [*prefix, coordinate, offset, clamp, bias]
    if method == "SampleCmp" and len(operands) == 3:
        reference, offset, clamp = operands
        name = "textureCompareOffsetClamp"
        return name, [*prefix, coordinate, reference, offset, clamp]
    return None


def _has_status(codegen, expr, resource_base):
    count = len(expr.args or [])
    if resource_base == "Buffer":
        return False
    if expr.method == "Load":
        return count == (
            4 if codegen.is_multisample_resource_base(resource_base) else 3
        )
    if resource_base in codegen.CUBE_TEXTURE_RESOURCE_BASES:
        return False
    count -= 1 + codegen.texture_method_uses_explicit_sampler(expr)
    return count in _STATUS_OPERANDS.get(expr.method, ())


def status_read(codegen, expr, resource_type, is_main=False):
    """CrossGL for a texture read that writes a status operand, or ``None`` for any other read."""
    if not _has_status(codegen, expr, codegen.resource_type_base(resource_type)):
        return None
    read = copy.copy(expr)
    read.args = expr.args[:-1]
    resource = codegen.generate_expression(expr.object, is_main)
    callee, arguments = codegen.crossgl_texture_call_parts(read, is_main)
    text = f"{callee}({', '.join([resource, *arguments])})"
    texels = getattr(codegen, "_status_texels", None)
    if (
        texels is None
        or callee not in TEXTURE_RESIDENCY_READS
        or split_call_text(text) is None
    ):
        codegen.refuse_texture_overload_extras(expr.method, ["status output"])
    texel = f"crosstl_status_texel_{len(texels)}"
    element = _element(codegen, resource_type)
    scalar = callee.startswith("textureCompare")
    prefix = element[0] if element else ""
    declared = "float" if scalar else f"{prefix}vec4"
    texels.append(f"{declared} {texel};")
    status = codegen.generate_expression(expr.args[-1], is_main)
    value = texel + _narrowing(codegen, resource_type, callee)
    return f"({status} = uint({TEXTURE_RESIDENCY_OPERATION}({text}, {texel})), {value})"


def status_texel_declarations(codegen, body, indent):
    """``body()``, the text of a function's body, after the declarations of the texels its status reads write."""
    codegen._status_texels = []
    try:
        text = body()
        return "".join(f"{'    ' * indent}{t}\n" for t in codegen._status_texels) + text
    finally:
        codegen._status_texels = None


def crossgl_resident_call(name, rendered_args):
    """``textureResident(int(status))`` for ``CheckAccessFullyMapped(status)``, or ``None`` for another callee."""
    if name != "CheckAccessFullyMapped" or len(rendered_args) != 1:
        return None
    return f"{TEXTURE_RESIDENT_OPERATION}(int({rendered_args[0]}))"


def texel_subscript(codegen, expr, is_main=False):
    """``texelFetch`` for ``texture[location]``, ``texture[location, sample]`` and ``buffer[index]``, else ``None``."""
    owner = codegen.matrix_value_type(expr.array)
    if owner is None or owner[1] or expr.index is None:
        # An element of an array of textures.
        return None
    resource_type = owner[0]
    base_type = codegen.resource_type_base(resource_type)
    if base_type not in codegen.SAMPLEABLE_RESOURCE_TYPES:
        return None
    operands = [expr.index]
    if codegen.is_multisample_resource_base(base_type) and isinstance(
        expr.index, ParenthesizedCommaNode
    ):
        operands = expr.index.expressions
    rendered = [codegen.generate_expression(expr.array, is_main)]
    rendered += [codegen.generate_expression(operand, is_main) for operand in operands]
    if len(rendered) == 2 and base_type != "Buffer":
        # The mip level, or the sample of a multisampled texture.
        rendered.append("0")
    text = f"texelFetch({', '.join(rendered)})"
    return narrowed_texel(codegen, resource_type, "texelFetch", text)
