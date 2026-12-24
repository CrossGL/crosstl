"""CrossGL's spellings of integer types, and call rewriting, for the passes that add integer helper functions."""

from __future__ import annotations

import re

from .hub_types import HubType
from .rewrite import call

__all__ = [
    "SCALAR_NAMES",
    "VECTOR_PREFIXES",
    "converted_operand",
    "narrow_vector_type",
    "replace_call",
    "type_spelling",
]

SCALAR_NAMES = {
    ("i", 32): "int",
    ("u", 32): "uint",
    ("i", 64): "int64_t",
    ("u", 64): "uint64_t",
}
VECTOR_PREFIXES = {
    ("i", 32): "ivec",
    ("u", 32): "uvec",
    ("i", 64): "i64vec",
    ("u", 64): "u64vec",
}
_NARROW_NAMES = {
    ("i", 8): "int8_t",
    ("u", 8): "uint8_t",
    ("i", 16): "int16_t",
    ("u", 16): "uint16_t",
}
_NARROW_VECTOR_PREFIXES = {
    ("i", 8): "i8vec",
    ("u", 8): "u8vec",
    ("i", 16): "i16vec",
    ("u", 16): "u16vec",
}


def type_spelling(value):
    """The CrossGL spelling of an integer type."""
    key = (value.kind, value.bits)
    if value.lanes == 1:
        return SCALAR_NAMES.get(key) or _NARROW_NAMES[key]
    prefix = VECTOR_PREFIXES.get(key) or _NARROW_VECTOR_PREFIXES[key]
    return f"{prefix}{value.lanes}"


_NARROW_VECTOR = re.compile(r"([iu])(8|16)vec([234])")


def narrow_vector_type(name):
    """The type of a CrossGL 8- or 16-bit integer vector spelling (``i16vec2``), which :mod:`.hub_types` lacks."""
    match = _NARROW_VECTOR.fullmatch(str(name or ""))
    if match is None:
        return None
    return HubType(match.group(1), int(match.group(2)), int(match.group(3)))


def converted_operand(argument, value, computed):
    """``argument`` as an operand of the ``computed`` type: converted or splat when its type differs."""
    if value == computed:
        return argument
    return call(type_spelling(computed), [argument])


def replace_call(node, replacement):
    """Make ``node`` the call ``replacement`` describes, in place, so its parent needs no update."""
    node.function = node.name = replacement.function
    node.arguments = node.args = replacement.arguments
    node.annotations = dict(replacement.annotations)
