"""The bytes at which HLSL places the 64-bit integers of a buffer, kept for the pairs of words that replace them.

HLSL aligns an ``int64_t`` in a constant buffer or a structured buffer to 8 bytes and a ``uint2`` to 4 (D3D11.3 section
5.3.7), so the pair that :mod:`.wide_integers` writes for ``key`` in ::

    struct Item { uint value; uint64_t key; };     StructuredBuffer<Item> items;

would be read from byte 4 instead of byte 8. :func:`placed_words` lists where the words of such buffers are before the
integers are replaced, and :func:`keep_places` puts them there afterwards:

* std430 aligns a ``uvec2`` to 8 bytes, so a structured buffer whose element it lays out as HLSL does becomes a std430
  buffer;
* the members of a constant buffer, and those of the structures it holds, get the offsets that they had.

A buffer that neither brings back is returned, and the program is refused. One example is a constant buffer with a
structure that another buffer lays out by other rules.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.buffer_member_layout import member_explicit_offset, member_is_row_major
from ..codegen.glsl_block_layout import (
    crossgl_layout_type,
    crossgl_struct_layout_type,
    member_explicit_alignment,
)
from ..codegen.hlsl_buffer_layout import (
    HLSL_CBUFFER_LAYOUT,
    HlslLayoutError,
    align_to,
    cbuffer_array_stride,
    struct_placements,
    structured_size_align,
)
from .hub_types import iter_structs
from .scoped_walk import parameter_type, program_stages
from .structured_layouts import (
    StructuredLayoutUnsupportedError,
    _buffer_type,
    declared_layout,
    layouts_agree,
)

__all__ = ["interface_structures", "keep_places", "placed_words"]

_STRUCTURED = "hlsl_structured"
_WIDE = frozenset({"long", "ulong"})
# Variables that neither the host nor another stage sees.
_OWN = frozenset(
    {"workgroup", "threadgroup", "groupshared", "shared", "static", "private", "const"}
)


def _words(layout_type, layout, start=0):
    """What decides where the values of ``layout_type`` are: the byte of each word, and the strides of arrays."""
    if layout_type.kind == "struct":
        placements = struct_placements(layout_type, layout)[0]
        return tuple(
            word
            for placement in placements
            for word in _words(placement.layout_type, layout, start + placement.offset)
        )
    if layout_type.kind == "array":
        if layout == HLSL_CBUFFER_LAYOUT:
            stride = cbuffer_array_stride(layout_type)
        else:
            stride = align_to(*structured_size_align(layout_type.element))
        return (*_words(layout_type.element, layout, start), ("stride", stride))
    if layout_type.kind == "scalar" and layout_type.scalar in _WIDE:
        return (start, start + 4)
    if layout_type.kind == "vector" and layout_type.scalar == "uint":
        return tuple(start + 4 * lane for lane in range(layout_type.components))
    if layout_type.kind == "vector" and layout_type.scalar in _WIDE:
        return tuple(start + 4 * word for word in range(2 * layout_type.components))
    return (start,)


def _members(struct):
    return [
        (
            member.name,
            member.member_type,
            member_is_row_major(member),
            member_explicit_offset(member),
            member_explicit_alignment(member),
        )
        for member in struct.members or []
    ]


class _Places:
    """The layouts of the buffers and blocks of one program."""

    def __init__(self, program):
        self.program = program
        self.structs = {
            struct.name: struct
            for struct in iter_structs(program)
            if isinstance(struct, A.StructNode)
        }

    def members_of(self, name):
        struct = self.structs.get(name)
        return None if struct is None else _members(struct)

    def words(self, node, layout):
        """The words of the declaration ``node`` under the rules of ``layout``, or ``None``."""
        try:
            if isinstance(node, A.StructNode):
                held = crossgl_struct_layout_type(
                    node.name, _members(node), self.members_of
                )
                return _words(held, layout)
            buffer = _buffer_type(node)
            if buffer is None:
                return None
            held = crossgl_layout_type(buffer[2], self.members_of, False)
            size = align_to(*structured_size_align(held))
            return (*_words(held, layout), ("stride", size))
        except HlslLayoutError:
            # The generator has its own diagnostics for a type without a layout.
            return None

    def starts(self, block):
        """The offsets of the members of the constant buffer ``block`` and of each structure it holds, by its name."""
        held = crossgl_struct_layout_type(block.name, _members(block), self.members_of)
        starts, pending = {}, [held]
        while pending:
            shape = pending.pop()
            if shape.kind == "array":
                pending.append(shape.element)
            elif shape.kind == "struct" and shape.struct_name not in starts:
                placements = struct_placements(shape, HLSL_CBUFFER_LAYOUT)[0]
                starts[shape.struct_name] = [place.offset for place in placements]
                pending.extend(member for _name, member in shape.members)
        return starts

    def in_std430(self, node):
        """Whether std430 puts the elements of the structured buffer ``node`` where HLSL does."""
        buffer = _buffer_type(node)
        try:
            return buffer is not None and layouts_agree(
                self.program, buffer[2], "hlsl", "std430", f"buffer '{node.name}'"
            )
        except StructuredLayoutUnsupportedError:
            return False


def placed_words(program):
    """The buffers and blocks of ``program`` that HLSL's rules lay out, each with its layout, its words and what
    :func:`keep_places` needs: the offsets of a block's members, or whether std430 agrees on a buffer's elements.
    """
    places, found = _Places(program), []
    for node in program.walk():
        layout = declared_layout(node)
        if layout not in (HLSL_CBUFFER_LAYOUT, _STRUCTURED):
            continue
        words = places.words(node, layout)
        if words is None:
            continue
        kept = places.in_std430(node) if layout == _STRUCTURED else places.starts(node)
        found.append((node, layout, words, kept))
    return found


def _place(members, starts):
    """Give ``members`` the byte offsets ``starts``."""
    for member, start in zip(members, starts):
        offset = A.LiteralNode(start, A.PrimitiveType("int"))
        member.attributes = [
            *(
                attribute
                for attribute in member.attributes or []
                if str(attribute.name).lower() not in ("offset", "packoffset")
            ),
            A.AttributeNode("offset", [offset]),
        ]


def keep_places(program, before):
    """Put the pairs of the declarations ``before`` where the integers were; return one where that is not possible."""
    places = _Places(program)
    for node, layout, words, kept in before:
        if places.words(node, layout) == words:
            continue
        if layout == _STRUCTURED:
            if not kept:
                return node
            for attribute in node.attributes:
                if attribute.name == "buffer_layout":
                    attribute.arguments = [A.IdentifierNode("std430")]
            continue
        now = places.starts(node)
        for name, starts in kept.items():
            if now[name] != starts:
                held = node if name == node.name else places.structs[name]
                _place(held.members, starts)
    # A structure whose members were placed for a constant buffer may be the element of another buffer too.
    for node, layout, words, _kept in before:
        if declared_layout(node) == layout and places.words(node, layout) != words:
            return node
    return None


def interface_structures(program):
    """The names of the structures that lie in a resource or pass between stages, whose bytes and members are fixed."""
    held = []
    stages = list(program_stages(program))
    for owner, field in [(program, "global_variables")] + [
        (stage, "local_variables") for stage in stages
    ]:
        for variable in getattr(owner, field, None) or []:
            if not {str(q).lower() for q in variable.qualifiers or []} & _OWN:
                held.append(variable.var_type)
    for owner, field in [(program, "cbuffers")] + [
        (stage, "local_cbuffers") for stage in stages
    ]:
        for block in getattr(owner, field, None) or []:
            held += [getattr(m, "member_type", None) for m in block.members or []]
    for stage in stages:
        entry = getattr(stage, "entry_point", None)
        if entry is not None:
            held.append(entry.return_type)
            held += [parameter_type(parameter) for parameter in entry.parameters or []]
    structs = {struct.name: struct for struct in iter_structs(program)}
    names, seen = set(), set()
    while held:
        node = held.pop()
        if not isinstance(node, A.ASTNode) or id(node) in seen:
            continue
        seen.add(id(node))
        name = str(getattr(node, "name", None) or "")
        if name in structs and name not in names:
            names.add(name)
            members = getattr(structs[name], "members", None) or []
            held += [getattr(member, "member_type", None) for member in members]
        for field in ("element_type", "pointee_type", "referenced_type"):
            held.append(getattr(node, field, None))
        held += getattr(node, "generic_args", None) or []
    return names
