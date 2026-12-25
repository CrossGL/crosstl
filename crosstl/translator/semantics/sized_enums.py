"""Enums that name an underlying type of another size than ``int``, as numbers of that type.

``enum class Kind : unsigned char { Leaf, Branch };`` takes one byte in C++, Metal and CUDA, also in a buffer. The
generators declare the enumerators as ``int`` constants and an enum-typed variable as an ``int``, or an enum of the
target without a size, so that the members behind it moved and the elements of ``Kind*`` lay four bytes apart.

:func:`lower_sized_enums` writes the underlying type in place of the enum, ``uint8 kind``, and a number of that type in
place of each enumerator, ``uint8(1)``. A ``case`` label and an array extent take the plain number. The passes for
narrow storage and arithmetic then treat the values as those of any other ``uint8``.
"""

from __future__ import annotations

import copy

from .. import ast as A
from .hub_types import type_from_node

__all__ = ["lower_sized_enums"]


def _has_own_size(enum):
    underlying = type_from_node(enum.underlying_type) if enum.underlying_type else None
    return underlying is not None and underlying.bits not in (0, 32)


def _literal(value):
    literal = A.LiteralNode(abs(value), A.PrimitiveType("int"))
    return A.UnaryOpNode("-", literal) if value < 0 else literal


class _Lowering:
    def __init__(self, enums, values):
        self.types = {enum.name: enum.underlying_type for enum in enums}
        self.numbers = {
            f"{enum.name}::{variant.name}": (
                enum,
                values[f"{enum.name}::{variant.name}"],
            )
            for enum in enums
            for variant in enum.variants
        }
        self.visited = set()

    def visit(self, value, is_constant=False):
        """``value`` without the enums, changed in place where it is a node or a list."""
        if isinstance(value, A.IdentifierNode) and value.name in self.numbers:
            enum, number = self.numbers[value.name]
            if is_constant:
                return _literal(number)
            name = str(getattr(enum.underlying_type, "name", enum.underlying_type))
            return A.FunctionCallNode(A.IdentifierNode(name), [_literal(number)])
        if isinstance(value, A.NamedType) and value.name in self.types:
            return copy.deepcopy(self.types[value.name])
        if isinstance(value, A.IdentifierNode) and value.name in self.types:
            # The function of a conversion, ``Kind(1)``.
            name = str(getattr(self.types[value.name], "name", self.types[value.name]))
            return A.IdentifierNode(name)
        if id(value) in self.visited:
            return value
        if isinstance(value, (list, dict)):
            self.visited.add(id(value))
            for key, item in (
                enumerate(value) if isinstance(value, list) else list(value.items())
            ):
                value[key] = self.visit(item, is_constant)
        elif isinstance(value, tuple):
            return tuple(self.visit(item, is_constant) for item in value)
        elif isinstance(value, A.ASTNode):
            self.visited.add(id(value))
            for field, item in list(vars(value).items()):
                if field in ("parent", "annotations", "source_location"):
                    continue
                constant = isinstance(value, A.CaseNode) and field == "value"
                constant |= isinstance(value, A.ArrayType) and field == "size"
                changed = self.visit(item, constant)
                if changed is not item:
                    setattr(value, field, changed)
        return value


def lower_sized_enums(program, enums, values):
    """Write the enums among ``enums`` whose size is not that of ``int`` as numbers; returns them.

    ``values`` maps ``E::A`` to the value of each enumerator that is known.
    """
    sized = [
        enum
        for enum in enums
        if _has_own_size(enum)
        and all(
            f"{enum.name}::{variant.name}" in values
            and not getattr(variant, "fields", None)
            and not getattr(variant, "data", None)
            for variant in enum.variants
        )
    ]
    if sized:
        _Lowering(sized, values).visit(program)
        dropped = set(map(id, sized))
        for owner in (program, *_stages(program)):
            for field, items in vars(owner).items():
                if isinstance(items, list) and field != "annotations":
                    items[:] = [item for item in items if id(item) not in dropped]
    return sized


def _stages(program):
    stages = getattr(program, "stages", None) or {}
    return stages.values() if hasattr(stages, "values") else stages
