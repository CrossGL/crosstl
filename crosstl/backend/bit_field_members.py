"""CrossGL's spelling of the bit-fields of HLSL and Slang structures.

CrossGL packs a run of bit-fields as C++ does and refuses the runs C++ compilers and shader compilers place
differently (:mod:`crosstl.translator.semantics.bit_fields`). DXC and slangc never put another member into the bytes a
run leaves free, and DXC starts a new storage unit where the size of the declared type changes. The importers say so
with an unnamed member of width 0, which ends the storage unit.
"""

from __future__ import annotations

from ..translator.semantics.hub_types import type_from_name

__all__ = ["BitFieldRun", "declares_bit_fields"]

_UNIT_END = "uint : 0;"


def _type_bits(type_name):
    """The bits of a scalar type, or of a vector's component; ``None`` for a type that is not one of these."""
    value_type = type_from_name(type_name)
    if value_type is None:
        return None
    return 32 if value_type.kind == "b" else value_type.bits


def declares_bit_fields(struct):
    """Whether a parsed structure has a bit-field, named or not."""
    return bool(getattr(struct, "unnamed_bit_fields", None)) or any(
        getattr(member, "bit_width", None) is not None
        or getattr(member, "unnamed_bit_fields", None)
        for member in getattr(struct, "members", None) or []
    )


class BitFieldRun:
    """Follows a structure's members in order and writes what CrossGL needs besides their declarations."""

    def __init__(self, map_type, width_text, *, splits_on_type_size):
        self.map_type = map_type
        self.width_text = width_text
        self.splits_on_type_size = splits_on_type_size
        self.bits = None
        self.open = False

    def _unit_end(self, type_name, is_bit_field):
        bits = _type_bits(type_name)
        if is_bit_field:
            ends = (
                self.open
                and self.splits_on_type_size
                and None not in (bits, self.bits)
                and bits != self.bits
            )
        else:
            # A member aligned to 32 bits never fits in the bytes a 32-bit unit leaves free.
            ends = self.open and not (bits == 32 and self.bits in (None, 32))
        self.open = is_bit_field
        self.bits = bits if is_bit_field else None
        return [_UNIT_END] if ends else []

    def unnamed(self, fields):
        """The member lines of unnamed bit-fields, given as ``(source type, width)``."""
        lines = []
        for source_type, width in fields or ():
            type_name = self.map_type(source_type)
            lines += self._unit_end(type_name, True)
            lines.append(f"{type_name} : {self.width_text(width)};")
        return lines

    def before(self, member, type_name):
        """The member lines to write before ``member``, whose CrossGL type is ``type_name``."""
        return [
            *self.unnamed(getattr(member, "unnamed_bit_fields", None)),
            *self._unit_end(type_name, getattr(member, "bit_width", None) is not None),
        ]

    def width_suffix(self, member):
        """``" : width"`` for a bit-field, and nothing for any other member."""
        width = getattr(member, "bit_width", None)
        return "" if width is None else f" : {self.width_text(width)}"
