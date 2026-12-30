"""The bytes at which a buffer holds vectors of 64-bit numbers, kept for the pairs of words that replace them.

std430 aligns a ``u64vec2`` to 16 bytes, and a ``u64vec3`` and a ``u64vec4`` to 32 (GLSL 4.60 section 7.6.2.2). The
structure of pairs that :mod:`.wide_integers` writes for one is aligned to 8, so what follows would move up::

    struct Item { double w; dvec4 c; };   ->   struct Item { uvec2 w; uint cgl_padding_0; ... uint cgl_padding_5;
                                                             cgl_wide_vec4 c; };

:func:`pad_wide_vectors` declares the bytes in front of such a member, and behind the last one, where the elements of an
array lie further apart. A constructor of the structure gets a zero for each padding word. A std140 block becomes one
with the rules of HLSL's constant buffers, where a member may start right behind a ``cgl_wide_vec3``.
"""

from __future__ import annotations

from typing import NamedTuple

from .. import ast as A
from ..codegen.buffer_member_layout import member_explicit_offset, member_is_row_major
from ..codegen.glsl_block_layout import (
    STD140_LAYOUT,
    STD430_LAYOUT,
    crossgl_struct_layout_type,
    declared_buffer_layout,
    layout_struct_placements,
    member_explicit_alignment,
)
from ..codegen.hlsl_buffer_layout import (
    BUFFER_LAYOUT_ATTRIBUTE,
    HLSL_CBUFFER_LAYOUT,
    HLSL_STRUCTURED_LAYOUT,
    HlslLayoutError,
)
from .hub_types import call_name, iter_structs
from .member_placements import (
    _sized,
    _storage_declarations,
    _storage_element,
    _storage_layout,
)
from .rewrite import iter_subtree_nodes
from .scoped_walk import program_stages

__all__ = ["Padding", "pad_wide_vectors"]

_WORD = 4
_END = "cgl_end"


class Padding:
    """Where a structure got padding: how many members it had, and the positions of the new ones."""

    def __init__(self, count, positions):
        self.count, self.positions = count, positions

    def fill(self, arguments):
        """Put a zero in the place of each padding word, where ``arguments`` has one value for each member."""
        if len(arguments) == self.count:
            for position in self.positions:
                arguments.insert(position, _zero())


def _zero():
    return A.LiteralNode(0, A.PrimitiveType("uint"))


def _named(type_node):
    """The name of the structure that a member of type ``type_node`` holds, alone or in arrays, or ``None``."""
    while isinstance(type_node, A.ArrayType):
        type_node = type_node.element_type
    if isinstance(type_node, A.NamedType) and not type_node.generic_args:
        return type_node.name
    return None


class _Layouts:
    def __init__(self, program, replaced, declared, refuse):
        self.replaced, self.declared, self.refuse = replaced, declared, refuse
        self.structs = {
            struct.name: struct
            for struct in iter_structs(program)
            if isinstance(struct, A.StructNode)
        }
        # The padded members of a structure by its name.
        self.padded = {}

    def entries(self, members, new):
        """The members as the layout functions take them, with their ``new`` types or those of the source."""
        result = []
        for member in members:
            held = _sized(member.member_type)
            if new:
                held = self.replaced(held) or held
            result.append(
                (
                    member.name,
                    held,
                    member_is_row_major(member),
                    member_explicit_offset(member),
                    member_explicit_alignment(member),
                )
            )
        return result

    def members_of(self, name, new):
        if new and name in self.declared:
            return self.entries(self.declared[name].members, False)
        if new and name in self.padded:
            return self.entries(self.padded[name], True)
        struct = self.structs.get(name)
        return None if struct is None else self.entries(struct.members or [], new)

    def placements(self, name, members, rules, root, new):
        """The offsets of ``members`` and the size of the structure they make."""
        held = crossgl_struct_layout_type(
            name, self.entries(members, new), lambda inner: self.members_of(inner, new)
        )
        placed, size = layout_struct_placements(held, rules, root)
        return [place.offset for place in placed], size

    def keeps(self, struct, listed, use):
        """Whether the members ``listed``, some of them padding, have the places that ``struct`` has in ``use``."""
        wanted, size = self.placements(
            struct.name, struct.members, use.rules, use.root, False
        )
        offsets, new_size = self.placements(
            struct.name, listed, use.new_rules, use.root, True
        )
        places = {member.name: offset for member, offset in zip(listed, offsets)}
        kept = [places[member.name] for member in struct.members] == wanted
        return kept and (use.root or new_size == size)

    def pad(self, struct, use):
        """The members of ``struct`` with the padding that keeps their places in ``use``, or ``None``."""
        rules, root = use.new_rules, use.root
        wanted, size = self.placements(
            struct.name, struct.members, use.rules, root, False
        )
        listed = []

        def fill(start, end):
            for _ in range(start, end, _WORD):
                word = A.PrimitiveType("uint")
                listed.append(A.StructMemberNode(self.fresh(struct, listed), word))

        def start(member):
            placed, _size = self.placements(
                struct.name, [*listed, member], rules, root, True
            )
            return placed[-1]

        def end():
            return start(A.StructMemberNode(_END, A.PrimitiveType("uint")))

        for member, offset in zip(struct.members, wanted):
            natural = start(member)
            if natural > offset:
                return None
            if natural < offset:
                fill(end(), offset)
            listed.append(member)
        if (
            not root
            and self.placements(struct.name, listed, rules, root, True)[1] != size
        ):
            fill(end(), size)
        return listed if self.keeps(struct, listed, use) else None

    @staticmethod
    def fresh(struct, listed):
        names = {member.name for member in (*struct.members, *listed)}
        number = 0
        while f"cgl_padding_{number}" in names:
            number += 1
        return f"cgl_padding_{number}"

    def pad_all(self, struct, uses):
        """The padded members of ``struct`` that keep its places in all ``uses``."""
        for use in uses:
            listed = self.pad(struct, use)
            if listed is not None and all(
                self.keeps(struct, listed, other) for other in uses
            ):
                return listed
        return self.refuse(
            f"'{struct.name}', whose members no padding puts where a buffer has them,",
            struct,
        )


class _Use(NamedTuple):
    """How a buffer or a block lays out a structure, and the rules by which the output does."""

    rules: str
    new_rules: str
    # Whether the structure is a block, whose size does not matter.
    root: bool


def _holders(program):
    """The structures or types in buffers and uniform blocks, each with its :class:`_Use`."""
    for declaration in _storage_declarations(program):
        found = _storage_element(declaration)
        if found is not None:
            layout = _storage_layout(declaration)
            # :mod:`.wide_integer_places` declares a structured buffer by std430's rules, or refuses it.
            layout = STD430_LAYOUT if layout == HLSL_STRUCTURED_LAYOUT else layout
            yield found[0], _Use(layout, layout, found[1])
    for owner, field in [(program, "cbuffers")] + [
        (stage, "local_cbuffers") for stage in program_stages(program)
    ]:
        for block in getattr(owner, field, None) or []:
            layout = _declared_layout(block)
            # std140 rounds the size of a structure up to 16 bytes, so nothing fits behind a structure of three pairs.
            new = HLSL_CBUFFER_LAYOUT if layout == STD140_LAYOUT else layout
            yield block, _Use(layout, new, True)


def _declared_layout(block):
    return (
        declared_buffer_layout(getattr(block, "attributes", None) or [])
        or STD140_LAYOUT
    )


def _declare_layout(block, layout):
    block.attributes = [
        attribute
        for attribute in block.attributes or []
        if attribute.name != BUFFER_LAYOUT_ATTRIBUTE
    ] + [A.AttributeNode(BUFFER_LAYOUT_ATTRIBUTE, [A.IdentifierNode(layout)])]


def pad_wide_vectors(program, replaced, declared, is_vector, refuse):
    """Pad the structures of ``program`` that a buffer holds and that have vectors of 64-bit numbers.

    ``replaced`` gives the new form of a type, ``declared`` the structures that the new forms name, ``is_vector``
    tells whether a member type is such a vector or an array of them, and ``refuse`` raises. Returns the
    :class:`Padding` of each structure by its name, and the names of all structures that a buffer holds.
    """
    layouts = _Layouts(program, replaced, declared, refuse)
    # The structures with such vectors, the innermost first, and what lays them out.
    uses, order, reached = {}, [], set()

    def visit(struct, use):
        names = {_named(member.member_type) for member in struct.members or []}
        inner = use._replace(root=False)
        changed = [
            visit(layouts.structs[name], inner)
            for name in sorted(filter(None, names))
            if name in layouts.structs
        ]
        reached.add(struct.name)
        if not any(changed) and not any(
            is_vector(member.member_type) for member in struct.members or []
        ):
            return False
        if struct.name not in uses:
            order.append(struct)
        found = uses.setdefault(struct.name, [])
        if use not in found:
            found.append(use)
        return True

    for holder, use in list(_holders(program)):
        block = isinstance(holder, A.StructNode)
        struct = holder if block else layouts.structs.get(_named(holder))
        # :mod:`.wide_integer_places` gives the members of HLSL's constant buffers offsets.
        if struct is None:
            continue
        if use.rules == HLSL_CBUFFER_LAYOUT:
            reached |= _all_names(struct, layouts.structs)
        elif visit(struct, use) and block and use.new_rules != use.rules:
            _declare_layout(struct, use.new_rules)
    paddings = {}
    for struct in order:
        try:
            listed = layouts.pad_all(struct, uses[struct.name])
        except HlslLayoutError:
            # The generator has its own diagnostics for a type without a layout.
            continue
        known = {id(member) for member in struct.members}
        positions = [i for i, member in enumerate(listed) if id(member) not in known]
        if positions:
            paddings[struct.name] = Padding(len(known), positions)
            layouts.padded[struct.name] = listed
    for struct in order:
        if struct.name in paddings:
            struct.members[:] = layouts.padded[struct.name]
    _fill_constructors(program, paddings)
    return paddings, reached


def _all_names(struct, structs):
    names, pending = set(), [struct]
    while pending:
        struct = pending.pop()
        if struct.name not in names:
            names.add(struct.name)
            held = map(_named, (member.member_type for member in struct.members or []))
            pending += [structs[name] for name in held if name in structs]
    return names


def _fill_constructors(program, paddings):
    if not paddings:
        return
    for node in iter_subtree_nodes(program):
        if isinstance(node, A.FunctionCallNode) and call_name(node) in paddings:
            paddings[call_name(node)].fill(node.arguments)
        elif isinstance(node, A.ConstructorNode) and not node.named_arguments:
            name = getattr(node.constructor_type, "name", None)
            if name in paddings:
                paddings[name].fill(node.arguments)
