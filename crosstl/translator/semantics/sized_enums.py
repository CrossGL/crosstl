"""Enums that name an underlying type other than ``int``, as numbers of that type.

``enum class Kind : unsigned char { Leaf, Branch };`` takes one byte in C++, Metal and CUDA, also in a buffer. The
generators declare the enumerators as ``int`` constants and an enum-typed variable as an ``int``, or an enum of the
target without a size, so that the members behind it moved and the elements of ``Kind*`` lay four bytes apart. An
enum of ``unsigned int`` compared, divided and converted its values above ``INT_MAX`` as negative ones.

:func:`lower_sized_enums` writes the underlying type in place of the enum, ``uint8 kind``, and a number of that type in
place of each enumerator, ``uint8(1)``. A ``case`` label and an array extent take the plain number. The passes for
narrow storage and arithmetic then treat the values as those of any other ``uint8``. The enumerators of an
``unsigned int``, which every target has, keep their names as constants: ``constant uint Kind_Leaf = 0;``.

An enum in a constant block becomes an ``int`` in the same way, because the block's members are placed by size. So does
one in a buffer whose elements have a layout of the source language. A kernel's argument ``Mode mode`` does for SPIR-V,
HLSL, WGSL, Slang and Rust, whose output puts it in such a block.
"""

from __future__ import annotations

import copy

from .. import ast as A
from ..argument_block_layouts import has_argument_marks
from .hub_types import iter_structs, type_from_node
from .warp import _entries

__all__ = ["enum_number_type", "lower_sized_enums"]

_PLACING_TARGETS = frozenset(
    {"directx", "hlsl", "rust", "slang", "spirv", "vulkan", "wgsl"}
)
# Their output keeps the source's own layout, with its enums.
_NATIVE_TARGETS = frozenset({"", "cgl", "crossgl", "cuda", "hip", "metal", "mojo"})
_INT = A.PrimitiveType("int")


def _has_own_type(enum):
    underlying = type_from_node(enum.underlying_type) if enum.underlying_type else None
    return (
        underlying is not None
        and underlying.bits != 0
        and (underlying.kind, underlying.bits) != ("i", 32)
    )


def _has_named_values(enum):
    """Whether the enumerators stay constants: every target has some form of a constant of up to 32 bits."""
    underlying = type_from_node(enum.underlying_type) if enum.underlying_type else None
    return underlying is not None and underlying.kind in "iu" and underlying.bits <= 32


def enum_number_type(enum, values):
    """The explicit base, unsigned int when its range is needed, or None for the default int."""
    if enum.underlying_type is not None:
        return enum.underlying_type
    own = [values.get(f"{enum.name}::{variant.name}") for variant in enum.variants]
    if own and None not in own and min(own) >= 0 and 1 << 31 <= max(own) < 1 << 32:
        return A.PrimitiveType("uint")
    return None


def _literal(value):
    literal = A.LiteralNode(abs(value), A.PrimitiveType("int"))
    return A.UnaryOpNode("-", literal) if value < 0 else literal


class _Lowering:
    def __init__(self, program, enums, values):
        self.program = program
        self.types = {enum.name: enum.underlying_type or _INT for enum in enums}
        self.named = {enum.name for enum in enums if _has_named_values(enum)}
        self.constants = {}
        self.numbers = {
            f"{enum.name}::{variant.name}": (
                enum,
                values[f"{enum.name}::{variant.name}"],
            )
            for enum in enums
            for variant in enum.variants
        }
        self.visited = set()

    def _constant(self, enumerator, number, underlying):
        """The name of the constant that holds an enumerator."""
        if enumerator not in self.constants:
            taken = {
                node.name
                for field in ("constants", "global_variables", "functions", "structs")
                for node in getattr(self.program, field, None) or []
            }
            taken |= {constant.name for constant in self.constants.values()}
            name = enumerator.replace("::", "_")
            while name in taken:
                name += "_"
            literal = _literal(number)
            if getattr(underlying, "name", "") == "uint":
                literal = A.LiteralNode(number, A.PrimitiveType("uint"))
            self.constants[enumerator] = A.ConstantNode(
                name, copy.deepcopy(underlying), literal
            )
        return self.constants[enumerator].name

    def visit(self, value, is_constant=False):
        """``value`` without the enums, changed in place where it is a node or a list."""
        if isinstance(value, A.IdentifierNode) and value.name in self.numbers:
            enum, number = self.numbers[value.name]
            if is_constant:
                return _literal(number)
            if enum.underlying_type is None:
                return _literal(number)
            if enum.name in self.named:
                return A.IdentifierNode(
                    self._constant(value.name, number, enum.underlying_type)
                )
            name = str(getattr(enum.underlying_type, "name", enum.underlying_type))
            return A.FunctionCallNode(A.IdentifierNode(name), [_literal(number)])
        if isinstance(value, A.NamedType) and value.name in self.types:
            return copy.deepcopy(self.types[value.name])
        if id(value) in self.visited:
            return value
        if isinstance(value, A.FunctionCallNode):
            # Only the callee of a conversion such as Kind(1) is a type.
            callee = value.function
            if isinstance(callee, A.IdentifierNode) and callee.name in self.types:
                kind = self.types[callee.name]
                value.function = value.name = A.IdentifierNode(
                    str(getattr(kind, "name", kind))
                )
        if isinstance(value, A.StageMap):
            # Several entries share a key, so that only their nodes change.
            for stage in value.values():
                self.visit(stage)
        elif isinstance(value, (list, dict)):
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
                # The generators declare enums in front of the program's constants.
                constant |= isinstance(value, A.EnumVariantNode) and field == "value"
                changed = self.visit(item, constant)
                if changed is not item:
                    setattr(value, field, changed)
        return value


def _constant_types(program):
    """The types of the values that the host gives the program in constant blocks."""
    for owner in (program, *_stages(program)):
        for field in ("cbuffers", "local_cbuffers"):
            for block in getattr(owner, field, None) or []:
                yield from (member.member_type for member in block.members or [])
        for field in ("global_variables", "local_variables"):
            for variable in getattr(owner, field, None) or []:
                kind = getattr(variable, "var_type", None)
                if "uniform" in (getattr(variable, "qualifiers", None) or []):
                    yield kind
                elif getattr(kind, "name", None) in ("ConstantBuffer", "cbuffer"):
                    yield from kind.generic_args or []


def _argument_types(program):
    for entry in _entries(program):
        yield from (parameter.param_type for parameter in entry.parameters or [])


def _laid_out_types(program, structs):
    """The types of the values that lie in a buffer or among a kernel's arguments by an explicit layout."""
    declarations = [*(getattr(program, "global_variables", None) or [])]
    for struct in structs.values():
        # The pointers of a structure that the host fills.
        declarations += getattr(struct, "members", None) or []
    for entry in _entries(program):
        declarations += entry.parameters or []
    for declaration in declarations:
        if any(
            getattr(attribute, "name", "") == "buffer_layout"
            for attribute in getattr(declaration, "attributes", None) or []
        ) or (
            isinstance(declaration, A.ParameterNode) and has_argument_marks(declaration)
        ):
            for field in ("var_type", "param_type", "member_type"):
                kind = getattr(declaration, field, None)
                if isinstance(kind, A.ArrayType) and kind.size is None:
                    kind = kind.element_type
                yield kind
                yield from getattr(kind, "generic_args", None) or []


def _names_in_blocks(program, target):
    """The names of the enums, and structures, that a block or laid-out buffer of ``program`` holds for ``target``."""
    if target in _NATIVE_TARGETS:
        return set()
    structs = {struct.name: struct for struct in iter_structs(program)}
    pending = list(_laid_out_types(program, structs))
    pending += _constant_types(program)
    if target in _PLACING_TARGETS:
        pending += _argument_types(program)
    found = set()
    while pending:
        kind = pending.pop()
        if isinstance(kind, A.ReferenceType):
            kind = kind.referenced_type
        while isinstance(kind, A.ArrayType) and kind.size is not None:
            kind = kind.element_type
        name = getattr(kind, "name", None)
        if name in structs and name not in found:
            found.add(name)
            members = getattr(structs[name], "members", None) or []
            pending += [member.member_type for member in members]
    return found


def lower_sized_enums(program, enums, values, target="", *, source="", numeric_uses=()):
    """Write the enums among ``enums`` that are no ``int``, or in a constant block, as numbers; returns them.

    ``enums`` is a view that can be read again. ``values`` maps ``E::A`` to the value of each enumerator that is known.
    """
    for enum in enums:
        enum.underlying_type = enum_number_type(enum, values)
    placed = _names_in_blocks(program, str(target or "").lower())
    # Metal allows duplicate integer discriminants and implicit integer
    # use of unscoped enumerators. Rust fieldless enums permit neither.
    numeric = source == "metal" and target == "rust"
    sized = [
        enum
        for enum in enums
        if (
            numeric
            or _has_own_type(enum)
            or enum.name in placed
            or enum.name in numeric_uses
        )
        and all(
            f"{enum.name}::{variant.name}" in values
            and not getattr(variant, "fields", None)
            and not getattr(variant, "data", None)
            for variant in enum.variants
        )
    ]
    if sized:
        lowering = _Lowering(program, sized, values)
        lowering.visit(program)
        if lowering.constants:
            constants = getattr(program, "constants", None) or []
            program.constants = [*lowering.constants.values(), *constants]
        dropped = set(map(id, sized))
        for owner in (program, *_stages(program)):
            for field, items in vars(owner).items():
                if isinstance(items, list) and field != "annotations":
                    items[:] = [item for item in items if id(item) not in dropped]
    return sized


def _stages(program):
    stages = getattr(program, "stages", None) or {}
    return stages.values() if hasattr(stages, "values") else stages
