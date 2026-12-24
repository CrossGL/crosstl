"""Slang for CrossGL's texture residency queries and minimum level-of-detail clamps.

Slang's texture methods have HLSL's overloads with a ``clamp`` and an ``out uint status`` operand, for a texture
with a sampler operand and for a combined one, so a query reads as in :mod:`.hlsl_texture_residency`::

    int code = ((texel = t.Sample(uv, int2(0), 0.0, status), true) ? int(status) : 0);

``Sample`` and ``SampleGrad`` take a clamp alone; ``SampleBias`` and ``SampleCmp`` take one only in front of a status,
so their clamped forms outside a query write a status nothing reads. Slang differs from HLSL in what it leaves out:
cube textures have neither overload (slangc reads the clamp as an offset, which SPIR-V forbids on a cube), gathers
and storage images none for SPIR-V, and comparisons with a gradient or a bias none at all. Those are refused.
"""

from __future__ import annotations

from .hlsl_texture_residency import _read_call_parts
from .texture_lod_clamp import (
    TextureLodClampUnsupportedError,
    _clamped,
    _lowered_base,
    join_call_text,
    split_call_text,
)
from .texture_residency import (
    HLSL_RESIDENCY_STATUS_ATTRIBUTE,
    _call_name,
    _refuse,
    _render_read,
    _resident_code,
    split_texture_residency_call,
)

__all__ = [
    "slang_texture_lod_clamp_call",
    "slang_texture_residency_call",
    "slang_texture_resident_call",
]

# The operands of a method after its sampler and before its offset, and whether a clamp follows the offset.
_FORMS = {
    "Sample": (1, True),
    "SampleBias": (2, True),
    "SampleGrad": (3, True),
    "SampleCmp": (2, True),
    "SampleLevel": (2, False),
    "SampleCmpLevel": (3, False),
    "SampleCmpLevelZero": (2, False),
    "Load": (1, False),
}
_CLAMP_WITHOUT_STATUS = frozenset({"Sample", "SampleGrad"})


def _offset_position(codegen, method, arguments):
    operands, _clamp = _FORMS[method]
    combined = method == "Load" or not codegen.is_explicit_sampler_argument(arguments)
    return operands if combined else operands + 1


def _shape(codegen, argument):
    resource_type = codegen.get_expression_type(argument)
    return str(
        codegen.sampled_texture_shape_type(resource_type)
        or codegen.resource_base_type(resource_type)
        or ""
    )


def _zero_offset(codegen, texture):
    shape = _shape(codegen, texture).removesuffix("Shadow")
    rank = 2 if "2DMS" in shape else codegen.texture_offset_rank(shape)
    return {None: None, 1: "0"}.get(rank, f"int{rank}(0)")


def _with_status(codegen, read, method, rendered, status):
    """``rendered`` with a zero offset and clamp where it has none and the status, or why there is no such form."""
    texture = read.arguments[0]
    if method not in _FORMS:
        return f"Slang's {method} has no overload with a status"
    if _call_name(read) == "imageLoad":
        return (
            "Slang's Load of a storage image has no overload with a status for SPIR-V"
        )
    offset = _zero_offset(codegen, texture)
    if offset is None:
        return "Slang's overloads with a status take an offset, and the texture has no offset dimension"
    position = _offset_position(codegen, method, read.arguments)
    if "2DMS" in _shape(codegen, texture):
        position = 2
    rendered = list(rendered)
    if len(rendered) == position:
        rendered.append(offset)
    if _FORMS[method][1] and len(rendered) == position + 1:
        rendered.append("0.0")
    return [*rendered, status]


def slang_texture_residency_call(codegen, args, call_node=None):
    """Slang for ``textureResidency``: the read's status overload, whose status is the residency code."""
    read, texel = split_texture_residency_call("slang", args, call_node)
    status = getattr(call_node, HLSL_RESIDENCY_STATUS_ATTRIBUTE, None)
    base_text = _render_read(codegen, read)
    parts = _read_call_parts(base_text, _call_name(read))
    receiver, _, method = (parts[0] if parts else "").rpartition(".")
    if not receiver and "2DMS" in _shape(codegen, read.arguments[0]):
        # A multisampled fetch is written ``texture[coordinate, sample]``.
        receiver, _, index = base_text.rstrip("]").partition("[")
        method, parts = "Load", split_call_text(f"{receiver}.Load({index})")
    if not status or not receiver or not parts:
        reason = "the query is outside a function body"
        if status:
            reason = f"the read lowered to '{base_text}', which is no texture method"
        return _refuse(codegen, "slang", base_text, reason, call_node)
    arguments = _with_status(codegen, read, method, parts[1], status)
    if isinstance(arguments, str):
        return _refuse(codegen, "slang", base_text, arguments, call_node)
    read_text = join_call_text(f"{receiver}.{method}", arguments)
    return f"(({codegen.generate_expression(texel)} = {read_text}, true) ? int({status}) : 0)"


def slang_texture_resident_call(codegen, args, call_node=None):
    """Slang for ``textureResident``: ``CheckAccessFullyMapped`` of the read's status."""
    code = codegen.generate_expression(_resident_code("slang", args, call_node))
    return f"CheckAccessFullyMapped(uint({code}))"


def slang_texture_lod_clamp_call(codegen, operation, args, call_node=None):
    """Slang for a clamped CrossGL texture operation, inside a residency query or alone."""
    call, base_text = _lowered_base(codegen, "Slang", operation, args, call_node)

    def lower():
        parts = split_call_text(base_text)
        method = parts[0].rpartition(".")[2] if parts else ""
        offset = _zero_offset(codegen, args[0])
        reason = None
        if method not in _FORMS or not _FORMS[method][1]:
            reason = f"the sample lowered to '{base_text}', which takes no clamp"
        elif offset is None:
            reason = "Slang takes a clamp after an offset, and the texture has no offset dimension"
        if reason is not None:
            raise TextureLodClampUnsupportedError("slang", operation, reason)
        rendered = list(parts[1])
        if len(rendered) == _offset_position(codegen, method, args):
            rendered.append(offset)
        rendered.append(codegen.generate_expression(call.clamp))
        status = getattr(call_node, HLSL_RESIDENCY_STATUS_ATTRIBUTE, None)
        if status and method not in _CLAMP_WITHOUT_STATUS:
            rendered.append(status)
        return join_call_text(parts[0], rendered)

    return _clamped(codegen, call_node, base_text, lower)
