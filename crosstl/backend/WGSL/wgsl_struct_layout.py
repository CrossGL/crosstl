"""The memory layout WGSL gives a host-shareable value (W3C WGSL, section 14.4), for the WGSL importer.

WGSL places a value the same way in every address space: by GLSL's std430 rules, except that ``@align(n)`` raises a
member's alignment and ``@size(n)`` the bytes it takes. CrossGL has neither attribute, so :func:`pad_structs` adds
members in the gaps std430 would not leave, inside and at the end of a structure.

A ``var<uniform>`` has that layout too, and WGSL only accepts one that std140 rules allow. The two still differ, for
example in the column stride of ``mat2x2<f32>`` (8 bytes, std140's is 16) and in what follows a nested structure.
:func:`uniform_layout` names the rules that place a type where WGSL does.
"""

from __future__ import annotations

from .wgsl_types import F16, U32, Array, Atomic, Matrix, Scalar, StructType, Vector

__all__ = ["pad_structs", "uniform_layout"]


def _up(alignment, offset):
    return (offset + alignment - 1) // alignment * alignment


def _argument(attributes, name, evaluate):
    for attribute in attributes:
        if attribute.name == name and attribute.args:
            return evaluate(attribute.args[0])
    return None


class _Layout:
    """``place(type)`` is ``(alignment, size, leaves)`` under std430 or std140 rules; ``leaves`` hold every offset
    and stride, so two layouts are the same when they are equal. A type without a layout raises ``KeyError``.
    """

    def __init__(self, struct_types, uniform):
        self.struct_types = struct_types
        self.minimum = 16 if uniform else 1

    def place(self, type_):
        if isinstance(type_, Atomic):
            return self.place(type_.elem)
        if isinstance(type_, Scalar):
            size = 2 if type_ == F16 else 4
            return size, size, ()
        if isinstance(type_, Vector):
            size = self.place(type_.elem)[1]
            return size * (2 if type_.size == 2 else 4), size * type_.size, ()
        if isinstance(type_, Matrix):
            return self._array(Vector(type_.rows, type_.elem), type_.cols)
        if isinstance(type_, Array):
            return self._array(type_.elem, type_.count or 1)
        return self._struct(self.struct_types[type_.name])

    def _array(self, element, count):
        alignment, size, leaves = self.place(element)
        alignment = max(alignment, self.minimum)
        stride = _up(alignment, size)
        return alignment, stride * count, ((0, stride, leaves),)

    def _struct(self, fields):
        alignment, end, leaves = self.minimum, 0, []
        for _name, type_, _attributes, _line in fields:
            member_alignment, size, member_leaves = self.place(type_)
            offset = _up(member_alignment, end)
            leaves.append((offset, 0, member_leaves))
            alignment, end = max(alignment, member_alignment), offset + size
        return alignment, _up(alignment, end), tuple(leaves)


def _is_entry_io(fields):
    return any(
        attribute.name in ("location", "builtin")
        for _name, _type, attributes, _line in fields
        for attribute in attributes
    )


class _Padding:
    """The members of one structure as they are written, with the ``padding`` members added to reach an offset."""

    def __init__(self, alignment, fresh, line):
        self.alignment, self.fresh, self.line = alignment, fresh, line
        self.members, self.added = [], set()

    def fill(self, cursor, target):
        while cursor < target:
            left = target - cursor
            if cursor % 16 == 0 and left >= 16 and self.alignment >= 16:
                type_, size = Vector(4, U32), 16
            elif cursor % 4 == 0 and left >= 4:
                type_, size = U32, 4
            else:
                type_, size = F16, 2
            member = self.fresh("padding")
            self.added.add(member)
            self.members.append((member, type_, [], self.line))
            cursor += size


def pad_structs(names, struct_types, evaluate, fresh):
    """Give the structures of ``struct_types`` (``names``, each after those it holds) the members that keep their
    ``@align`` and ``@size``; returns the names of the members added to each."""
    padding, alignments = {}, {}
    natural = _Layout(struct_types, uniform=False)

    def alignment_of(type_):
        element = _element(type_)
        if isinstance(element, StructType) and element.name in alignments:
            return alignments[element.name]
        return natural.place(type_)[0]

    for name in names:
        fields = struct_types[name]
        if _is_entry_io(fields) or not any(
            getattr(_element(type_), "name", None) in alignments
            or any(attribute.name in ("align", "size") for attribute in attributes)
            for _member, type_, attributes, _line in fields
        ):
            continue
        aligned = [
            _argument(attributes, "align", evaluate) or alignment_of(type_)
            for _member, type_, attributes, _line in fields
        ]
        padded = _Padding(max(aligned), fresh, fields[0][3])
        # ``cursor`` is where std430 has reached in the written members, ``end`` where WGSL has.
        cursor = end = 0
        for (member, type_, attributes, line), alignment in zip(fields, aligned):
            natural_alignment, size, _leaves = natural.place(type_)
            offset = _up(alignment, end)
            if _up(natural_alignment, cursor) != offset:
                padded.fill(cursor, offset)
            kept = [a for a in attributes if a.name not in ("align", "size")]
            padded.members.append((member, type_, kept, line))
            cursor = offset + size
            end = offset + (_argument(attributes, "size", evaluate) or size)
        written = max(natural.place(type_)[0] for _m, type_, _a, _l in padded.members)
        size = _up(padded.alignment, end)
        last = fields[-1][1]
        runtime_sized = isinstance(last, Array) and last.count is None
        if not runtime_sized and _up(written, cursor) != size:
            padded.fill(cursor, size)
        struct_types[name] = padded.members
        alignments[name] = padded.alignment
        padding[name] = padded.added
    return padding


def _element(type_):
    while isinstance(type_, Array):
        type_ = type_.elem
    return type_


def uniform_layout(type_, struct_types):
    """``"std140"`` when those rules place ``type_`` as WGSL does, else ``"std430"``."""
    shared = _Layout(struct_types, uniform=False).place(type_)[2]
    return (
        "std140"
        if _Layout(struct_types, uniform=True).place(type_)[2] == shared
        else "std430"
    )
