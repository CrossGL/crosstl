"""The width of HLSL's minimum-precision types in buffers.

``min16float``, ``min10float``, ``min16int``, ``min12int`` and ``min16uint`` allow an implementation to compute with fewer
bits. Memory is not part of that: DXC and FXC give each of them 32 bits in constant, structured and byte-address buffers,
because the host cannot know what the GPU does. The importer read them as 16-bit types everywhere, so a translation took
every later member of the buffer from the wrong offset::

    struct Light { min16float3 colour; float range; };   // range at byte 12, not at 8 or 6
    StructuredBuffer<Light> lights;

:func:`store_min_precision` gives the members and elements of buffers their 32-bit type. Local variables, parameters and
stage inputs keep the 16-bit one, and HLSL's implicit conversions join them.

A program compiled with ``-enable-16bit-types`` has no minimum precision: DXC reads ``min16float`` as ``float16_t``, which
takes two bytes in a buffer as well. The lexer respells the tokens then (:func:`native_16_bit_token`), by the rule that
:mod:`.half_width` states for ``half``.
"""

from __future__ import annotations

import re

from ..common_ast import StructNode, VariableNode
from .namespaces import TYPE_FIELDS
from .struct_methods import walk

__all__ = [
    "child_values",
    "native_16_bit_token",
    "store_min_precision",
    "stored_type_name",
]

_STORED = {
    "min16float": "float",
    "min10float": "float",
    "min16int": "int",
    "min12int": "int",
    "min16uint": "uint",
}
_NATIVE = {
    "min16float": "float16_t",
    "min10float": "float16_t",
    "min16int": "int16_t",
    "min12int": "int16_t",
    "min16uint": "uint16_t",
}
_MIN_PRECISION = re.compile(rf"\b({'|'.join(_STORED)})((?:[1-4](?:x[1-4])?)?)\b")
_NAME = re.compile(r"[A-Za-z_]\w*")
# Resources whose elements lie in memory as the program declares them. Typed buffers and textures have a format.
_MEMORY_RESOURCE = re.compile(
    r"\b(?:ConstantBuffer|TextureBuffer|(?:RW|Append|Consume|RasterizerOrdered)?StructuredBuffer)\s*<(.*)>",
    re.DOTALL,
)
_BYTE_ADDRESS_ACCESS = re.compile(r"\s*(?:Load|Store)\s*<(.*)>\s*", re.DOTALL)
# Global variables that are not members of the ``$Globals`` constant buffer.
_NOT_UNIFORM = frozenset({"static", "groupshared"})


def native_16_bit_token(text: str) -> str | None:
    """The type that the token ``text`` names under ``-enable-16bit-types``, or ``None`` for other tokens."""
    match = _MIN_PRECISION.fullmatch(text)
    return match and _NATIVE[match.group(1)] + match.group(2)


def stored_type_name(name):
    """``name`` with every minimum-precision type in it as the 32-bit type that memory holds."""
    if not isinstance(name, str):
        return name
    return _MIN_PRECISION.sub(
        lambda match: _STORED[match.group(1)] + match.group(2), name
    )


def child_values(node):
    """The attributes of ``node`` that may hold nodes of the program below it."""
    return [
        value
        for name, value in vars(node).items()
        if name not in ("parent", "source_location", "type_aliases")
    ]


class _Storage:
    def __init__(self, ast):
        self.ast = ast
        self.aliases = {
            alias.name: str(getattr(alias, "alias_type", None) or alias.original_type)
            for alias in getattr(ast, "typedefs", None) or []
        }
        self.structs = {
            struct.name: struct
            for struct in getattr(ast, "structs", None) or []
            if isinstance(struct, StructNode)
        }
        self.stored = set()

    def type_name(self, spelling):
        """The type that a buffer holds for ``spelling``; the structures it names hold theirs from now on."""

        def named(match):
            name, seen = match.group(0), set()
            while name in self.aliases and name not in seen:
                seen.add(name)
                name = self.aliases[name]
            if name in self.structs:
                self.store(self.structs[name])
            # An alias stays unless it names a minimum-precision type.
            return name if _MIN_PRECISION.search(name) else match.group(0)

        return stored_type_name(_NAME.sub(named, str(spelling)))

    def store(self, struct):
        if id(struct) in self.stored:
            return
        self.stored.add(id(struct))
        for member in struct.members or []:
            if isinstance(member, VariableNode) and member.vtype:
                self._set(member, "vtype", self.type_name(member.vtype))

    @staticmethod
    def _set(node, field, spelling):
        if getattr(node, field) != spelling:
            setattr(node, field, spelling)

    def _element(self, pattern, node, field):
        spelling = getattr(node, field, None)
        match = pattern.search(spelling) if isinstance(spelling, str) else None
        if match is not None:
            start, end = match.span(1)
            element = self.type_name(spelling[start:end])
            self._set(node, field, spelling[:start] + element + spelling[end:])

    def run(self):
        for struct in list(getattr(self.ast, "structs", None) or []):
            if getattr(struct, "is_cbuffer", False):
                self.store(struct)
        for node in getattr(self.ast, "cbuffers", None) or []:
            self.store(node)
        for node in getattr(self.ast, "global_variables", None) or []:
            qualifiers = {str(name) for name in getattr(node, "qualifiers", None) or []}
            if isinstance(node, VariableNode) and not qualifiers & _NOT_UNIFORM:
                self._set(node, "vtype", self.type_name(node.vtype))
        for node in walk(self.ast, child_values):
            for field in (*TYPE_FIELDS, "original_type"):
                self._element(_MEMORY_RESOURCE, node, field)
            if hasattr(node, "member"):
                self._element(_BYTE_ADDRESS_ACCESS, node, "member")


def store_min_precision(ast) -> None:
    """Give the minimum-precision members and elements of the buffers of ``ast`` the 32 bits they take in memory."""
    _Storage(ast).run()
