"""``alignas`` structures in the constant blocks whose bytes a generator reads itself.

``struct alignas(16) Lobe { packed_half4 a; };`` starts at a multiple of 16 bytes and takes 16 in Metal, wherever
another structure or an array holds it. The word rewriting of :mod:`.structured_layouts` knows that from the
``@metal_alignas(16)`` of the structure. The planners of the HLSL and GLSL generators place a value by its members,
and read a ``Lobe`` behind a ``packed_float2`` at byte 8.

:func:`align_first_members` gives the first member of such a structure the alignment, ``@align(16)``, which aligns the
structure as well (C++14 [dcl.align]).
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.glsl_block_layout import declared_buffer_layout
from .constant_reference_layouts import TARGETS
from .hub_types import iter_structs
from .structured_layouts import metal_alignment

__all__ = ["align_first_members"]


def align_first_members(program, target) -> None:
    """Align the ``alignas`` structures of the blocks of ``program`` with MSL's layout by their first members."""
    if target not in TARGETS or not isinstance(program, A.ShaderNode):
        return
    structs = {struct.name: struct for struct in iter_structs(program)}
    pending = [
        member.member_type
        for block in getattr(program, "cbuffers", None) or []
        if declared_buffer_layout(block.attributes) == "metal"
        for member in block.members or []
    ]
    placed = set()
    while pending:
        held = pending.pop()
        while isinstance(held, A.ArrayType):
            held = held.element_type
        name = getattr(held, "name", None)
        if name not in structs or name in placed:
            continue
        placed.add(name)
        members = [
            member
            for member in getattr(structs[name], "members", None) or []
            if isinstance(member, A.StructMemberNode)
        ]
        pending += [member.member_type for member in members]
        alignment = metal_alignment(structs[name], f"structure {name}")
        if alignment and members:
            members[0].attributes = [
                *(members[0].attributes or []),
                A.AttributeNode(
                    "align", [A.LiteralNode(alignment, A.PrimitiveType("int"))]
                ),
            ]
