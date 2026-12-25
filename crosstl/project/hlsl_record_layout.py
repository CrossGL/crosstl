"""Record layouts of HLSL structured-buffer elements that hold vectors, matrices or other structures.

A storage record (:mod:`.storage_record_layout`) is a flat list of scalars and scalar arrays. An HLSL structured buffer
aligns every vector and matrix to its scalar and leaves no gap between their components, so a ``float3`` has the
layout of ``float[3]``, and a nested structure lists its members in place. CrossTL's HLSL output declares such
elements for buffers whose source layout has padding (:mod:`crosstl.translator.semantics.padded_layouts`); their record
names each padding member, so the stride and the offsets are the source's.
"""

from __future__ import annotations

import re
from typing import Any

from .storage_record_layout import storage_record_layout

__all__ = ["hlsl_record_layout"]

_STRUCT = re.compile(r"\bstruct\s+([A-Za-z_]\w*)\s*\{([^{}]*)\}\s*;")
_MEMBER = re.compile(r"\s*([A-Za-z_]\w*)\s+([A-Za-z_]\w*)\s*((?:\[\s*\d+\s*\])*)\s*")
_SIZES = {
    "float": 4,
    "int": 4,
    "uint": 4,
    "int64_t": 8,
    "uint64_t": 8,
    "double": 8,
    "float16_t": 2,
    "int16_t": 2,
    "uint16_t": 2,
}
_VALUE = re.compile(rf"({'|'.join(_SIZES)})(?:([1-4])(?:x([1-4]))?)?")
_MAX_FIELDS = 64


class _Unsupported(Exception):
    pass


class _Record:
    """The scalar fields of one structure, with the places the HLSL layout gives them."""

    def __init__(self, structs):
        self.structs = structs
        self.fields: list[tuple[str, str, int | None]] = []
        self.offset = 0
        self.gaps = 0

    def members(self, name):
        *members, tail = self.structs[name].split(";")
        if tail.strip() or not members:
            raise _Unsupported
        for text in members:
            match = _MEMBER.fullmatch(text)
            if match is None:
                raise _Unsupported
            extents = [int(extent) for extent in re.findall(r"\d+", match.group(3))]
            yield match.group(1), match.group(2), extents

    def alignment(self, type_name, active=()):
        value = _VALUE.fullmatch(type_name)
        if value is not None:
            return _SIZES[value.group(1)]
        if type_name not in self.structs or type_name in active:
            raise _Unsupported
        active = (*active, type_name)
        return max(
            self.alignment(member, active)
            for member, _name, _extents in self.members(type_name)
        )

    def align(self, alignment):
        """Name the bytes that a nested structure's alignment skips: a flat record does not show them."""
        gap = -self.offset % alignment
        for scalar, size in (("uint16_t", 2), ("uint", 4)):
            if gap and (gap % 4 or size == 4):
                self.add(scalar, f"structure_gap{self.gaps}", None)
                self.gaps += 1
                gap -= size

    def add(self, scalar, name, count):
        if len(self.fields) == _MAX_FIELDS:
            raise _Unsupported
        size = _SIZES[scalar]
        self.offset += -self.offset % size + size * (count or 1)
        self.fields.append((scalar, name, count))

    def structure(self, name, prefix=""):
        for type_name, member, extents in self.members(name):
            value = _VALUE.fullmatch(type_name)
            if value is not None:
                scalar, rows, columns = value.groups()
                count = int(rows or 1) * int(columns or 1)
                for extent in extents:
                    count *= extent
                single = rows is None and not extents
                self.add(scalar, prefix + member, None if single else count)
                continue
            if len(extents) > 1:
                raise _Unsupported
            alignment = self.alignment(type_name)
            for index in range(extents[0]) if extents else (None,):
                place = "" if index is None else f"{index}_"
                self.align(alignment)
                self.structure(type_name, f"{prefix}{member}_{place}")
                self.align(alignment)


def hlsl_record_layout(type_name: str, source: str) -> dict[str, Any] | None:
    """The record layout of ``StructuredBuffer<type_name>`` in the HLSL text ``source``, or ``None``."""
    structs = {}
    for match in _STRUCT.finditer(source):
        if match.group(1) in structs:
            return None
        structs[match.group(1)] = match.group(2)
    if type_name not in structs:
        return None
    record = _Record(structs)
    try:
        record.alignment(type_name)
        record.structure(type_name)
        layout = storage_record_layout(
            type_name, record.fields, storage_layout="hlsl-structured-buffer"
        )
    except (_Unsupported, ValueError):
        return None
    # Hosts pass records as 32-bit words.
    return layout if layout["elementStrideBytes"] % 4 == 0 else None
