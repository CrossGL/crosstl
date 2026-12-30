"""Structure members at the bytes a CrossGL block or buffer places them, for the OpenCL C emitter.

OpenCL C aligns a vector to its size and stores a 3-lane vector in the space of four (OpenCL C 3.0 section 6.3.5), so
``struct { float3 a; float b; }`` has ``b`` at byte 16, where GLSL, HLSL and a packed MSL vector have it at byte 12.
A structure that a kernel shares with the host keeps the declared bytes with these members:

- a *packed* vector is the structure ``cgl_packed_float3 { float x, y, z; }``, aligned to its scalar. A read of the
  whole vector is ``cgl_unpack_float3(s.a)``, a write ``s.a = cgl_pack_float3(v)`` and one lane is ``s.a.y``;
- an array whose elements sit 16 bytes apart, as in std140 and HLSL constant buffers, holds 4-lane elements;
- an array or matrix whose last element leaves room for the next member, as HLSL constant buffers pack them, is one
  ``flat`` array of scalars, read with ``vload``;
- a ``bool`` is the integer the source language stores: a ``uchar`` in the layout of C and Metal, else 32 bits;
- unnamed space in the declared layout is a ``cgl_pad`` member.

:meth:`OpenCLLayoutMixin.place_struct` lays the members of one structure out by the declared rules and refuses a member
no OpenCL C type puts at its bytes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from .. import ast as A
from .buffer_member_layout import (
    member_explicit_offset,
    member_has_explicit_placement,
    member_is_packed,
    member_is_row_major,
)
from .glsl_block_layout import (
    METAL_LAYOUT,
    STD140_LAYOUT,
    STD430_LAYOUT,
    crossgl_struct_layout_type,
    declared_buffer_layout,
    layout_struct_placements,
    member_explicit_alignment,
)
from .glsl_hlsl_cbuffer import layout_scalar_offsets
from .hlsl_buffer_layout import (
    HLSL_CBUFFER_LAYOUT,
    HlslLayoutError,
    with_byte_booleans,
)
from .opencl_refusals import refuse
from .opencl_types import CLType, declaration, scalar_name, spell, value
from .push_constant_blocks import is_push_constant
from .union_layout import UnionLayoutCollector

__all__ = ["OpenCLLayoutMixin", "pack", "support_types", "unpack"]


def _align(offset, alignment):
    return -(-offset // alignment) * alignment


@dataclass(frozen=True)
class _Shape:
    """How OpenCL C stores a value: its size, its alignment and the byte offset of each scalar."""

    size: int
    align: int
    offsets: tuple


def _vector_shape(t):
    if t.is_bool:
        refuse("layout: a bool value, whose size OpenCL C leaves to the implementation")
    width = t.value.bits // 8
    offsets = tuple(width * lane for lane in range(t.lanes))
    if t.packed:
        return _Shape(width * t.lanes, width, offsets)
    size = width * (4 if t.lanes == 3 else t.lanes)
    return _Shape(size, size, offsets)


# Packed values ----------------------------------------------------------------------------------------------------
def unpack(text, t):
    """The plain value of a member stored as ``t``, and its type."""
    if t.flat:
        return _flat_value(text, t)
    if t.stored is not None:
        from .opencl_builtins import convert

        plain = replace(t, stored=None)
        inner, stored = unpack(text, t.stored)
        return convert(inner, stored, plain), plain
    if t.packed:
        plain = replace(t, packed=False)
        return f"cgl_unpack_{spell(plain)}({text})", plain
    return text, t


def _flat_value(text, t):
    """The value of type ``t`` whose registers start at the scalar pointer ``text``; an array stays a pointer."""
    plain = replace(t, flat=False)
    if t.kind == "array":
        return text, t
    if t.kind == "matrix":
        columns = [
            f"vload{t.element.lanes}(0, {text} + {4 * k})" for k in range(t.size)
        ]
        return f"(({spell(plain)}){{{{{', '.join(columns)}}}}})", plain
    if t.is_scalar:
        return f"(*({text}))", plain
    return f"vload{t.lanes}(0, {text})", plain


def flat_element(text, index, t):
    """Element ``index`` of the flat array or matrix ``text`` of type ``t``: its first scalar and its type."""
    element, registers = t.element, 1
    inner = element
    while inner.kind in ("array", "matrix"):
        registers *= inner.size
        inner = inner.element
    return f"{text} + {4 * registers} * ({index})", replace(element, flat=True)


def pack(text, t):
    """The plain value ``text`` as the packed member type ``t`` stores it."""
    return f"cgl_pack_{spell(replace(t, packed=False))}({text})"


_SUPPORT_NAME = re.compile(
    r"\bcgl_(?:(?:un)?pack_|packed_)([a-z]+)([234])\b|\bcgl_(float|double|half)([234])x([234])\b"
)


def support_types(text):
    """``(name, definition)`` of each packed vector and matrix type that ``text`` names."""
    found = {}
    names = sorted({m.group(0) for m in _SUPPORT_NAME.finditer(text)})
    for name in names:
        scalar, lanes, element, columns, rows = _SUPPORT_NAME.fullmatch(name).groups()
        if element is not None:
            found[name] = f"typedef struct {name} {{\n    {element}{rows} c[{columns}];\n}} {name};"
            continue
        packed = f"cgl_packed_{scalar}{lanes}"
        members = ", ".join("xyzw"[: int(lanes)])
        found[packed] = (
            f"typedef struct {packed} {{\n    {scalar} {members};\n}} {packed};"
        )
    for name in names:
        match = re.fullmatch(r"cgl_(un)?pack_([a-z]+)([234])", name)
        if match is None:
            continue
        unpacks, scalar, lanes = match.groups()
        plain, packed = f"{scalar}{lanes}", f"cgl_packed_{scalar}{lanes}"
        lanes = ", ".join(f"v.{c}" for c in "xyzw"[: int(lanes)])
        if unpacks:
            found[name] = (
                f"{plain} {name}({packed} v);\n"
                f"{plain} {name}({packed} v) {{\n    return ({plain})({lanes});\n}}"
            )
        else:
            found[name] = (
                f"{packed} {name}({plain} v);\n"
                f"{packed} {name}({plain} v) {{\n    {packed} p = {{{lanes}}};\n    return p;\n}}"
            )
    return list(found.items())


class OpenCLLayoutMixin:
    """Places the members of the structures a kernel shares with the host."""

    def note_packed_members(self, name):
        """Store the 3-lane members of structure ``name`` packed, as the structured-buffer rules place them."""
        if name in self.placed_structs:
            refuse(
                f"resource: the structure '{name}' is laid out differently in a buffer and in a constant block"
            )
        self.packed_structs.add(name)
        self.struct_fields[name] = [
            (
                source,
                cl,
                replace(t, packed=True) if t.is_value and t.lanes == 3 else t,
            )
            for source, cl, t in self.struct_fields[name]
        ]

    def note_byte_flags(self, t):
        """Store the ``bool`` values of the structure ``t`` in one byte each, as C and C++ do."""
        if t.kind == "array":
            self.note_byte_flags(t.element)
        if t.kind != "struct":
            return
        fields = []
        for source, cl, member in self.struct_fields[t.name]:
            self.note_byte_flags(member)
            if member.is_value and member.is_bool:
                member = replace(member, stored=value("u", 8, member.lanes))
            elif member.kind == "array" and member.element.is_value:
                element = member.element
                if element.is_bool:
                    element = replace(element, stored=value("u", 8, element.lanes))
                    member = replace(member, element=element)
            fields.append((source, cl, member))
        self.struct_fields[t.name] = fields

    def holds_flags(self, t):
        """Whether the structure ``t`` has a ``bool`` that no type of a fixed size stores."""
        while t.kind == "array":
            t = t.element
        if t.kind == "struct":
            return any(
                self.holds_flags(member) for _, _, member in self.struct_fields[t.name]
            )
        return t.is_value and t.is_bool and t.stored is None

    def shape(self, t, *, with_offsets=True):
        """The :class:`_Shape` of a value of type ``t``."""
        if t.stored is not None:
            return self.shape(t.stored, with_offsets=with_offsets)
        if t.flat:
            offsets = tuple(_flat_offsets(t))
            return _Shape(offsets[-1] + 4, 4, offsets)
        if t.is_value:
            return _vector_shape(t)
        if t.kind == "matrix":
            t = CLType("array", element=t.element, size=t.size)
        if t.kind == "array":
            element = self.shape(t.element, with_offsets=with_offsets)
            if t.slots:
                element = _Shape(16, 16, element.offsets)
            return _Shape(
                element.size * t.size,
                element.align,
                (
                    tuple(
                        element.size * k + o
                        for k in range(t.size)
                        for o in element.offsets
                    )
                    if with_offsets
                    else ()
                ),
            )
        if t.kind != "struct":
            refuse(f"layout: a {t.kind} has no bytes in a buffer")
        if t.name in self.union_layouts:
            # Declarations are emitted in dependency order. A nested union
            # already has its final size and alignment.
            return self.union_shapes[t.name]
        cursor, alignment, offsets = 0, 1, []
        for source, _cl, member in self.struct_fields[t.name]:
            inner = self.shape(member, with_offsets=with_offsets)
            cursor = _align(cursor, inner.align)
            if with_offsets and source is not None:  # Padding holds no value.
                offsets += [cursor + o for o in inner.offsets]
            cursor += inner.size
            alignment = max(alignment, inner.align)
        return _Shape(_align(cursor, alignment), alignment, tuple(offsets))

    def _union_layout(self, name):
        """Check the recorded byte layout against the final OpenCL C member types."""
        layout = self.union_layouts[name]
        arguments = layout.arguments or []
        if len(arguments) != 4:
            refuse(f"layout: invalid @union_layout on '{name}'")
        size, alignment = map(self.constant_int, arguments[:2])
        order = getattr(arguments[2], "name", None) or getattr(
            arguments[2], "value", None
        )
        if order != "little_endian":
            refuse(f"layout: union '{name}' requires little-endian storage")
        if not size or not alignment or alignment <= 0 or alignment & (alignment - 1):
            refuse(f"layout: invalid size or alignment of union '{name}'")
        fields = self.struct_fields[name]
        if not fields:
            refuse(f"layout: union '{name}' has no members")
        extent, natural = 0, 1
        for member, (source, _, t) in zip(self.structs[name].members, fields):
            attr = UnionLayoutCollector.attribute(member, "union_member_layout")
            shape = self.shape(t, with_offsets=False)
            if attr is None or tuple(map(self.constant_int, attr.arguments or [])) != (
                0,
                shape.size,
                shape.align,
            ):
                refuse(
                    f"layout: '{name}.{source}' needs @union_member_layout(0, {shape.size}, {shape.align}) in OpenCL C"
                )
            extent = max(extent, shape.size)
            natural = max(natural, shape.align)
        if alignment < natural or _align(extent, alignment) != size:
            refuse(
                f"layout: OpenCL C cannot preserve the size and alignment of union '{name}'"
            )
        return _Shape(size, alignment, ()), natural

    def union_keyword(self, name):
        """An OpenCL C union, increasing its natural alignment only when the source requires it."""
        shape, natural = self._union_layout(name)
        self.union_shapes[name] = shape
        if shape.align > natural:
            return f"union __attribute__((aligned({shape.align})))"
        return "union"

    # Declared layouts ---------------------------------------------------------------------------------------------
    def _layout_members(self, name):
        node = self.structs.get(name)
        if not isinstance(node, A.StructNode):
            return None
        return self._member_tuples(node)

    def _member_tuples(self, node):
        return [
            (
                member.name,
                member.member_type,
                member_is_row_major(member),
                member_explicit_offset(member),
                member_explicit_alignment(member),
                member_is_packed(member),
            )
            for member in node.members or []
        ]

    def place_block(self, node, name, struct):
        """Lay the structure ``struct`` of the constant block or uniform ``node`` out by its declared rules."""
        layout = declared_buffer_layout(getattr(node, "attributes", None)) or (
            STD430_LAYOUT if is_push_constant(node) else STD140_LAYOUT
        )
        try:
            declared = crossgl_struct_layout_type(
                struct,
                self._member_tuples(self.structs[struct]),
                self._layout_members,
                constant_value=self.constant_int,
            )
            if layout == METAL_LAYOUT:
                declared = with_byte_booleans(declared) or declared
            self.place_struct(struct, declared, layout, root=True)
        except HlslLayoutError as error:
            if self._natural(CLType("struct", name=struct)) and not any(
                member_has_explicit_placement(member)
                for member in self.structs[struct].members or []
            ):
                return
            refuse(f"resource: '{name}': {error}")

    def _natural(self, t):
        """Whether every rule places ``t`` alike: a structure of plain scalars."""
        return all(
            member.is_scalar and not member.is_bool
            for _source, _cl, member in self.struct_fields[t.name]
        )

    def place_struct(self, name, declared, layout, root=False):
        """Give the members of structure ``name`` the types and padding that put them at ``declared``'s offsets."""
        if name in self.union_layouts:
            refuse(
                f"resource: union '{name}' cannot use the sequential layout of a constant block"
            )
        if any(declared.row_major for _n, declared in declared.members):
            refuse(f"resource: '{name}' holds a row-major matrix")
        placements, size = layout_struct_placements(declared, layout, root)
        fields, cursor, alignment = [], 0, 1
        for index, ((source, cl, t), placement) in enumerate(
            zip(self._plain_fields(name), placements)
        ):
            end = (
                placements[index + 1].offset
                if index + 1 < len(placements)
                else None if root else _align(size, 16)
            )
            t = self._placed_member(f"{name}.{source}", t, placement, layout, end)
            shape = self.shape(t)
            start = _align(cursor, shape.align)
            if start < placement.offset:
                fields.append(self._pad(len(fields), cursor, placement.offset))
            fields.append((source, cl, t))
            cursor = placement.offset + shape.size
            alignment = max(alignment, shape.align)
        if not root:
            if layout == HLSL_CBUFFER_LAYOUT:
                # The next element of an array of this structure starts at a new register.
                size = _align(size, 16)
            if _align(cursor, alignment) < size:
                fields.append(self._pad(len(fields), cursor, size))
        if name in self.packed_structs and fields != self.struct_fields[name]:
            refuse(
                f"resource: the structure '{name}' is laid out differently in a buffer and in a constant block"
            )
        if self.placed_structs.setdefault(name, fields) != fields:
            refuse(
                f"resource: the structure '{name}' is laid out by two different rules"
            )
        self.struct_fields[name] = fields

    def _plain_fields(self, name):
        if name not in self.unplaced_fields:
            self.unplaced_fields[name] = [
                (source, cl, replace(t, packed=False))
                for source, cl, t in self.struct_fields[name]
            ]
        return self.unplaced_fields[name]

    def _pad(self, index, start, end):
        unit, width = (value("u", 32), 4) if start % 4 == 0 else (value("u", 8), 1)
        return (
            None,
            f"cgl_pad{index}",
            CLType("array", element=unit, size=(end - start) // width),
        )

    def _placed_member(self, name, t, placement, layout, end):
        """The type that stores a member of type ``t`` at ``placement``, before the byte ``end`` when there is one."""
        inner, declared = t, placement.layout_type
        while inner.kind == "array":
            inner, declared = inner.element, declared.element
        if inner.kind == "struct":
            self.place_struct(inner.name, declared, layout)
        expected = tuple(layout_scalar_offsets(placement.layout_type, layout, 0))
        for candidate in _storage_types(t, 8 if layout == METAL_LAYOUT else 32):
            shape = self.shape(candidate)
            if (
                shape.offsets == expected
                and placement.offset % shape.align == 0
                and (end is None or placement.offset + shape.size <= end)
            ):
                return candidate
        refuse(
            f"resource: '{name}' is at byte {placement.offset} of its {layout} layout, where no OpenCL C member type "
            "places its values"
        )


def _flat_offsets(t, start=0):
    if t.is_value:
        return [start + 4 * lane for lane in range(t.lanes)]
    stride = len({o // 16 for o in _flat_offsets(t.element)}) * 16
    return [
        o for k in range(t.size) for o in _flat_offsets(t.element, start + k * stride)
    ]


def _storage_types(t, flag_bits=32):
    """The types that may store a member of type ``t``, plainest first; a ``bool`` takes ``flag_bits``."""
    if t.is_value:
        if t.is_bool:
            stored = value("u", flag_bits, t.lanes)
            for candidate in _storage_types(stored):
                yield replace(t, stored=candidate)
            return
        yield t
        if t.is_vector:
            yield replace(t, packed=True)
        return
    if t.kind == "array" and t.element.is_value:
        for element in _storage_types(t.element, flag_bits):
            yield replace(t, element=element)
        if t.element.value.bits == 32 and flag_bits == 32:
            element = t.element
            if element.is_bool:
                element = replace(element, stored=value("u", 32, element.lanes))
            yield replace(t, element=element, slots=True)
    else:
        yield t
        if t.kind == "array" and t.element.kind == "array":
            # The rows of ``packed_float3 v[2][3]``.
            for element in _storage_types(t.element, flag_bits):
                if not element.flat and not element.slots:
                    yield replace(t, element=element)
    inner = t
    while inner.kind in ("array", "matrix"):
        inner = inner.element
    if inner.is_value and not inner.is_bool and inner.value.bits == 32:
        yield replace(t, flat=True)


def slot_element(text, t):
    """The element ``text`` of an array of 16-byte elements, whose lanes are ``t``'s."""
    lanes = (t.stored or t).lanes
    return text if lanes == 4 else f"{text}.{'xyzw'[:lanes]}"


def member_declaration(t, name):
    """The declaration of a structure member stored as ``t``."""
    inner = t
    sizes = ""
    if t.flat:
        while inner.kind in ("array", "matrix"):
            inner = inner.element
        return f"{scalar_name(inner)} {name}[{_flat_offsets(t)[-1] // 4 + 1}]"
    while inner.kind == "array":
        sizes += f"[{inner.size}]"
        if inner.slots:
            stored = inner.element.stored or inner.element
            return f"{scalar_name(stored)}4 {name}{sizes}"
        inner = inner.element
    inner = inner.stored or inner
    return declaration(inner, f"{name}{sizes}")
