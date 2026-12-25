"""Slang constant buffers declared with HLSL constant-buffer packing.

A CrossGL ``cbuffer`` marked ``@ buffer_layout(hlsl_cbuffer)`` holds its members where HLSL packs them into 16-byte
registers: ``float a; float3 b;`` puts ``b`` at byte 4. slangc lays a constant buffer out by HLSL packing only for
Direct3D; for SPIR-V it uses std140, so ``b`` moved to byte 16 and every read after it took other bytes than the
host wrote.

slangc keeps a member's ``packoffset(c<N>.<component>)`` for SPIR-V as well, so the generator writes one for every
member of such a buffer whose offsets differ between the two rule sets. ``packoffset`` places only the buffer's own
members. A buffer whose members cannot be placed that way is read from registers instead
(:mod:`.slang_block_registers`): a struct, array or matrix inside a
member that std140 lays out differently from HLSL (its inside stays std140), or a member that HLSL packs into the
padding std140 reserves after an array, matrix or struct. ``float a[2]; float b;`` puts ``b`` at byte 20, inside the
32 bytes a std140 ``float[2]`` takes, and Vulkan's layout rules forbid that overlap (Vulkan 1.3 section 15.6.4).

A buffer of no declared layout, or of std140, whose members name their bytes with ``@ offset(N)`` gets a ``packoffset``
for each member too (:func:`slang_placed_packoffsets`).
"""

from __future__ import annotations

from .buffer_member_layout import (
    member_explicit_offset,
    member_is_packed,
    member_is_row_major,
)
from .glsl_block_layout import (
    STD140_LAYOUT,
    block_size,
    block_struct_placements,
    check_block_interior_matches_hlsl,
    crossgl_struct_layout_type,
    declared_buffer_layout,
    member_explicit_alignment,
)
from .hlsl_buffer_layout import (
    CBUFFER_REGISTER_SIZE,
    HLSL_CBUFFER_LAYOUT,
    HlslLayoutError,
    cbuffer_struct_placements,
)

__all__ = [
    "slang_block_layout_type",
    "slang_hlsl_cbuffer_packoffsets",
    "slang_packoffset_places",
    "slang_placed_packoffsets",
]

_COMPONENTS = "xyzw"


def _member_tuples(members, placed):
    return [
        (
            member.name,
            member.member_type,
            member_is_row_major(member),
            member_explicit_offset(member) if placed else None,
            member_explicit_alignment(member) if placed else None,
            member_is_packed(member),
        )
        for member in members
        if hasattr(member, "member_type")
    ]


def _packoffset(offset):
    register, byte = divmod(offset, CBUFFER_REGISTER_SIZE)
    component = byte // 4
    if component == 0:
        return f"c{register}"
    return f"c{register}.{_COMPONENTS[component]}"


def slang_block_layout_type(codegen, node, placed=True):
    """The layout type of a constant buffer; ``placed`` keeps the ``@ offset`` and ``@ align`` of its own members."""

    def struct_members(name):
        struct = codegen.user_structs_by_name.get(name)
        if struct is None:
            return None
        return _member_tuples(getattr(struct, "members", None) or [], True)

    return crossgl_struct_layout_type(
        node.name, _member_tuples(node.members, placed), struct_members, (node.name,)
    )


def _hlsl_placements(codegen, node):
    """The HLSL placements of the buffer's members; raises :class:`HlslLayoutError` when std140 cannot hold them."""
    layout_type = slang_block_layout_type(codegen, node)
    hlsl, _size = cbuffer_struct_placements(layout_type)
    std140_end = 0
    for placement in hlsl:
        check_block_interior_matches_hlsl(
            placement.name, placement.layout_type, STD140_LAYOUT
        )
        if placement.offset < std140_end:
            raise HlslLayoutError(
                f"member '{placement.name}' sits at byte {placement.offset} under HLSL packing, inside the "
                f"{STD140_LAYOUT} extent of the member before it, which ends at byte {std140_end}"
            )
        std140_end = placement.offset + block_size(placement.layout_type, STD140_LAYOUT)
    plain = slang_block_layout_type(codegen, node, placed=False)
    std140, _std140_size = block_struct_placements(plain, STD140_LAYOUT, root=True)
    return hlsl, [placement.offset for placement in std140]


def _names_registers(node):
    """Whether a member of the buffer names its own ``packoffset``."""
    return any(
        str(getattr(attr, "name", "")).lower() == "packoffset"
        for member in node.members
        for attr in getattr(member, "attributes", None) or ()
    )


def slang_packoffset_places(codegen, node):
    """Whether ``packoffset`` can put every value of an HLSL-packed constant buffer where HLSL packs it."""
    if _names_registers(node):
        return True
    try:
        _hlsl_placements(codegen, node)
    except HlslLayoutError:
        return False
    return True


def slang_placed_packoffsets(layout_type):
    """``{member name: " : packoffset(...)"}`` for a std140 block with explicit offsets.

    Raises :class:`HlslLayoutError` where the inside of a member differs between std140, which slangc uses for SPIR-V,
    and HLSL's packing, which it uses for Direct3D.
    """
    placements, _size = block_struct_placements(layout_type, STD140_LAYOUT, root=True)
    for placement in placements:
        check_block_interior_matches_hlsl(
            placement.name, placement.layout_type, STD140_LAYOUT
        )
    return {
        placement.name: f" : packoffset({_packoffset(placement.offset)})"
        for placement in placements
    }


def _explicit_packoffsets(codegen, node):
    """The ``packoffset`` of each member of a buffer whose ``@ offset`` members std140 or HLSL place elsewhere."""
    if _names_registers(node) or not any(
        member_explicit_offset(member) is not None
        or member_explicit_alignment(member) is not None
        for member in node.members
        if hasattr(member, "member_type")
    ):
        return None
    layout_type = slang_block_layout_type(codegen, node)
    plain = slang_block_layout_type(codegen, node, placed=False)
    placed, _size = block_struct_placements(layout_type, STD140_LAYOUT, root=True)
    rules = (
        block_struct_placements(plain, STD140_LAYOUT, root=True)[0],
        cbuffer_struct_placements(plain)[0],
    )
    offsets = [placement.offset for placement in placed]
    if all([member.offset for member in found] == offsets for found in rules):
        return None
    return slang_placed_packoffsets(layout_type)


def slang_hlsl_cbuffer_packoffsets(codegen, node):
    """``{member name: " : packoffset(...)"}`` for an HLSL-packed constant buffer, or ``None`` when none is needed.

    ``None`` stands for a buffer without ``@ buffer_layout(hlsl_cbuffer)`` and without explicit offsets, one whose members name their own
    ``packoffset``, and one whose HLSL offsets are its std140 offsets.
    """
    layout = declared_buffer_layout(getattr(node, "attributes", None))
    if layout in {None, STD140_LAYOUT}:
        return _explicit_packoffsets(codegen, node)
    if layout != HLSL_CBUFFER_LAYOUT:
        return None
    if _names_registers(node):
        return None
    hlsl, std140_offsets = _hlsl_placements(codegen, node)
    if [placement.offset for placement in hlsl] == std140_offsets:
        return None
    return {
        placement.name: f" : packoffset({_packoffset(placement.offset)})"
        for placement in hlsl
    }
