"""HLSL's ``sizeof`` of a structure: the bytes of an element in a structured buffer."""

from __future__ import annotations

import re

from .. import ast as A
from .sizeof_operands import operand_spelling
from .structure_instances import structure_instance
from .structured_layouts import (
    StructuredLayoutUnsupportedError,
    _layout,
    _round,
    _Shapes,
)

__all__ = ["HlslSizes"]

_INTEGER_MATRIX = re.compile(r"(int|uint|bool)([234])x([234])")
_INTEGER_KINDS = {"int": "i", "uint": "u", "bool": "b"}


class HlslSizes(_Shapes):
    """The sizes of one program's types, with those that no buffer holds in this form when the layouts are computed.

    Generic structures are concrete and bit-fields packed by then. Integer matrices are structures of vectors.
    """

    def __init__(self, program):
        super().__init__(program, "hlsl")

    def of(self, type_node, context):
        name = str(getattr(type_node, "name", ""))
        integers = _INTEGER_MATRIX.fullmatch(name)
        if integers:
            kind = _INTEGER_KINDS[integers[1]]
            return self.opaque(type_node, kind, 32, int(integers[2]), int(integers[3]))
        struct = self.structs.get(name)
        if struct is not None and struct.generic_params:
            spelled = operand_spelling(type_node)
            if spelled not in self.structs:
                arguments = getattr(type_node, "generic_args", None) or []
                self.structs[spelled] = structure_instance(struct, arguments, spelled)
            return self.of(A.NamedType(spelled), context)
        for member in getattr(struct, "members", None) or []:
            if getattr(member, "bit_width", None) is not None:
                raise StructuredLayoutUnsupportedError(
                    f"{context}, member {member.name}: a bit-field has no size of its own"
                )
        return super().of(type_node, context)

    def size(self, type_node) -> int:
        """The bytes of ``type_node``, which :class:`StructuredLayoutUnsupportedError` refuses without a layout."""
        size, alignment, _leaves = _layout(self.of(type_node, "sizeof"), "hlsl")
        return _round(size, alignment)
