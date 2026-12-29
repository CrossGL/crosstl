"""Members of a storage block that ``@offset`` or ``@align`` moves, for the targets that place members by rule alone.

GLSL's ``layout(offset = 256)`` in a ``buffer`` block (GLSL 4.60 section 4.4.5) skips the bytes in front of a member,
usually fields of the host that the shader does not read. SPIR-V output writes the offset. The others declare the
block by its layout's rules, so :func:`pad_placed_block_members` declares the bytes in between::

    uint count;                         uint count;
    uint first @offset(16);     ->      uint cgl_padding_0; ... uint cgl_padding_2;
                                        uint first;

Only the structure of a block is padded, whose members are read and written one by one. A structure that a buffer
holds as its elements is stored as a whole too, which would overwrite the host's bytes, so
:mod:`.member_placements` refuses it.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.glsl_block_layout import (
    SCALAR_BLOCK_LAYOUT,
    crossgl_struct_layout_type,
    layout_struct_placements,
)
from ..codegen.hlsl_buffer_layout import HLSL_STRUCTURED_LAYOUT, HlslLayoutError
from .hub_types import call_name, iter_functions
from .member_placements import (
    KEEPING_TARGETS,
    SPIRV_TARGETS,
    _sized,
    _storage_declarations,
    _storage_element,
    _storage_layout,
    _struct_name,
    _Structs,
)
from .rewrite import iter_subtree_nodes

__all__ = ["pad_placed_block_members"]

_PLACEMENTS = frozenset({"offset", "align"})
_WORD, _VECTOR = 4, 16


def _placements(structs, struct, members, layout, placed):
    value = crossgl_struct_layout_type(
        struct.name,
        [
            (item[0], _sized(item[1]), *item[2:])
            for item in structs.tuples(members, placed)
        ],
        lambda inner: structs.members(inner, placed),
        (struct.name,),
    )
    return [item.offset for item in layout_struct_placements(value, layout, True)[0]]


def _padding(start, end, names):
    """Members that cover the bytes from ``start`` to ``end``, which are multiples of four."""
    found = []

    def add(type_node):
        name = f"cgl_padding_{len(found)}"
        while name in names:
            name += "_"
        names.add(name)
        found.append(A.StructMemberNode(name, type_node))

    while start < end and (start % _VECTOR or end - start < _VECTOR):
        add(A.PrimitiveType("uint"))
        start += _WORD
    count = (end - start) // _VECTOR
    if count:
        add(A.ArrayType(A.VectorType(A.PrimitiveType("uint"), 4), count))
        start += count * _VECTOR
    while start < end:
        add(A.PrimitiveType("uint"))
        start += _WORD
    return found


def _end(structs, struct, members, layout):
    """Where a word behind ``members`` would start."""
    word = A.StructMemberNode("cgl_end", A.PrimitiveType("uint"))
    return _placements(structs, struct, [*members, word], layout, False)[-1]


def _padded(structs, struct, layout):
    """The members of ``struct`` with the bytes in front of each placed one declared, or ``None``."""
    members = [m for m in struct.members if isinstance(m, A.StructMemberNode)]
    if len(members) != len(struct.members):
        return None
    try:
        wanted = _placements(structs, struct, members, layout, True)
        names = {member.name for member in members}
        listed = []
        for member, offset in zip(members, wanted):
            if _placements(structs, struct, [*listed, member], layout, False)[-1] != (
                offset
            ):
                end = _end(structs, struct, listed, layout)
                listed += _padding(end, offset - offset % _WORD, names)
            listed.append(member)
        placed = dict(
            zip(
                (member.name for member in listed),
                _placements(structs, struct, listed, layout, False),
            )
        )
    except HlslLayoutError:
        return None
    if [placed[member.name] for member in members] != wanted:
        return None
    return listed


def _value_uses(program):
    """The structures that a variable, a parameter, a member or a constructor of ``program`` holds as a value."""
    names = set()
    for function in iter_functions(program):
        names.add(_struct_name(function.return_type))
        for node in iter_subtree_nodes(function.body):
            if isinstance(node, A.VariableNode):
                names.add(_struct_name(node.var_type))
            elif isinstance(node, A.FunctionCallNode):
                names.add(call_name(node))
    return names


def pad_placed_block_members(program, target) -> None:
    """Declare the gaps that ``@offset`` and ``@align`` leave in the storage blocks of ``program``."""
    target = str(target or "").lower()
    if target in KEEPING_TARGETS | SPIRV_TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return
    structs = _Structs(program)
    layouts, elements = {}, set()
    for declaration in _storage_declarations(program):
        element, block = _storage_element(declaration) or (None, False)
        name = _struct_name(element) if element is not None else None
        struct = structs.structs.get(name)
        if struct is None:
            continue
        if block:
            layouts.setdefault(name, set()).add(_storage_layout(declaration))
        else:
            elements.add(name)
    values = None
    for name, found in layouts.items():
        struct = structs.structs[name]
        if name in elements or len(found) > 1:
            continue
        if not any(_attributes(member) & _PLACEMENTS for member in struct.members):
            continue
        layout = next(iter(found))
        rules = SCALAR_BLOCK_LAYOUT if layout == HLSL_STRUCTURED_LAYOUT else layout
        if not structs.storage_placements_move(name, struct.members, rules, True):
            continue
        if values is None:
            values = _value_uses(program)
        if name in values:
            continue
        members = _padded(structs, struct, rules)
        if members is not None:
            struct.members[:] = members
            for member in members:
                member.attributes = [
                    attribute
                    for attribute in member.attributes or []
                    if str(attribute.name).lower() not in _PLACEMENTS
                ]


def _attributes(member):
    return {
        str(attribute.name).lower()
        for attribute in getattr(member, "attributes", None) or []
    }
