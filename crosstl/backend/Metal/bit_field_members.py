"""Bit-fields of Metal structures, ``uint kind : 4;`` ([class.bit]).

CrossGL packs bit-fields into storage units as Clang does (:mod:`crosstl.translator.semantics.bit_fields`), so the
importer writes them as they are. A size or a buffer layout counts the units that hold them.

An operand of ``uint kind : 4`` is an ``int``, because that holds each of its values ([conv.prom]/5):
``float(h.kind - 5)`` may be negative. CrossGL computes with the declared type, so the importer writes the conversion.

A ``bool`` takes one byte in Metal and four in CrossGL's bit-fields, as in HLSL. ``@bit_unit(8)`` says so.
"""

from __future__ import annotations

import re

from ...translator.codegen.array_utils import evaluate_literal_int_expression
from .MetalAst import (
    AssignmentNode,
    BinaryOpNode,
    CastNode,
    MemberAccessNode,
    VariableNode,
)

__all__ = [
    "BitFieldUnits",
    "collect_bit_fields",
    "has_dependent_bit_fields",
    "keep_bit_field",
    "parse_bit_field_width",
    "promote_bit_fields",
    "promote_selected_bit_fields",
    "promoted_bit_field_update",
    "storage_members",
    "with_bit_fields",
]

_FIELDS = {"bitfield_width", "unnamed_bit_fields", "bit_fields_behind"}
_DECLARATOR_END = re.compile(r"(?<=[\w>\]])(?=\s*(?:@|$))")
_WIDE = {"int", "uint", "long", "ulong"}
_UNITS = {1: "uchar", 2: "ushort", 4: "uint", 8: "ulong"}


def parse_bit_field_width(parser):
    """The width behind the declarator at the cursor, or ``None`` when it declares no bit-field."""
    if parser.current_token[0] != "COLON":
        return None
    parser.eat("COLON")
    return parser.parse_conditional()


def keep_bit_field(member, width, unnamed):
    """Record on ``member`` its own ``width`` and the ``(type, width)`` of the ``unnamed`` bit-fields before it."""
    if width is not None:
        member.bitfield_width = width
    if unnamed:
        member.unnamed_bit_fields = list(unnamed)
        unnamed.clear()


def with_bit_fields(codegen, member, declaration):
    """``declaration`` of ``member`` with its width, between the unnamed bit-fields recorded on ``member``."""

    def spelled(vtype, declaration, width):
        bits = _bits(codegen, width)
        if bits is None:
            bits = codegen.generate_expression(width, False)
        unit = "@bit_unit(8) " if codegen.map_type(vtype) == "bool" else ""
        # CrossGL writes attributes behind the width: ``uint a : 4 @id(3)``.
        return unit + _DECLARATOR_END.sub(f" : {bits}", declaration, count=1)

    def unnamed(fields):
        return [
            spelled(vtype, codegen.map_type(vtype), width)
            for vtype, width in getattr(member, fields, None) or ()
        ]

    if getattr(member, "bitfield_width", None) is not None:
        declaration = spelled(member.vtype, declaration, member.bitfield_width)

    return ";\n        ".join(
        [*unnamed("unnamed_bit_fields"), declaration, *unnamed("bit_fields_behind")]
    )


def storage_members(codegen, struct):
    """The members of ``struct`` with an unsigned member for each unit of its bit-fields.

    A structure whose units are not known keeps its bit-fields: one with bit-fields of several sizes in a row, or with
    a member behind them that Clang puts into their last unit.
    """
    members = [
        member
        for member in getattr(struct, "members", None) or []
        if not isinstance(member, VariableNode)
        or "static" not in {str(q).lower() for q in member.qualifiers or []}
    ]
    if not any(_FIELDS & vars(member).keys() for member in members):
        return members
    units = _Units(codegen)
    for member in members:
        if not isinstance(member, VariableNode):
            units.members.append(member)
            continue
        fields = list(getattr(member, "unnamed_bit_fields", None) or ())
        width = getattr(member, "bitfield_width", None)
        if width is not None:
            fields.append((member.vtype, width))
        behind = getattr(member, "bit_fields_behind", None) or ()
        if not (
            all(units.add(*field) for field in fields)
            and (width is not None or units.end(member))
            and all(units.add(*field) for field in behind)
        ):
            return members
    return units.members


def has_dependent_bit_fields(codegen, struct):
    """Whether the width of a bit-field of the class template ``struct`` depends on its parameters.

    CrossGL reads a width as a number, which only the instances have.
    """
    return bool(getattr(struct, "template_parameters", None)) and any(
        _bits(codegen, member.bitfield_width) is None
        for member in collect_bit_fields(struct).values()
    )


def collect_bit_fields(struct):
    """The bit-fields of ``struct`` by name."""
    return {
        member.name: member
        for member in getattr(struct, "members", None) or []
        if getattr(member, "bitfield_width", None) is not None
    }


def promote_bit_fields(codegen, node, *operands):
    """Convert those of the ``operands`` of ``node`` that are bit-fields to the type C++ computes them in."""
    for name in operands if codegen.bit_fields else ():
        operand = getattr(node, name)
        if not isinstance(operand, MemberAccessNode):
            continue
        owner = codegen.expression_metal_type(operand.object)
        owner = owner and codegen.normalized_metal_type(
            codegen.resolve_type_alias(owner)
        )
        member = codegen.bit_fields.get(owner, {}).get(str(operand.member))
        promoted = member and _promoted_type(codegen, member)
        if promoted:
            setattr(node, name, CastNode(promoted, operand))


def promote_selected_bit_fields(codegen, node):
    """Convert a bit-field that ``? :`` selects next to a value of another type ([expr.cond]/7)."""
    if codegen.bit_fields:
        types = {
            codegen.expression_metal_type(side)
            for side in (node.true_expr, node.false_expr)
        }
        if len(types) > 1:
            promote_bit_fields(codegen, node, "true_expr", "false_expr")


def promoted_bit_field_update(codegen, node):
    """``p.kind /= n`` as ``p.kind = p.kind / n``, or ``None`` when CrossGL's update has the value of C++.

    The other operators have the same low bits for ``uint`` and ``int``. A place that may not be evaluated twice keeps
    its update.
    """
    if (
        not codegen.bit_fields
        or node.operator not in {"/=", "%="}
        or not codegen.metal_side_effect_free_lvalue_part(node.left)
    ):
        return None
    value = BinaryOpNode(node.left, node.operator[:-1], node.right)
    promote_bit_fields(codegen, value, "left")
    if value.left is node.left:
        return None
    value.source_location = getattr(node, "source_location", None)
    update = AssignmentNode(node.left, value, "=")
    update.source_location = value.source_location
    return update


def _promoted_type(codegen, member):
    declared = codegen.normalized_metal_type(codegen.resolve_type_alias(member.vtype))
    bits = _bits(codegen, member.bitfield_width)
    if declared not in _WIDE or bits is None:
        # Arithmetic converts a narrower type to ``int`` itself.
        return None
    if bits < 32 or bits == 32 and declared == "long":
        return "int" if declared != "int" else None
    return "uint" if bits == 32 and declared == "ulong" else None


def _bits(codegen, width):
    bits = evaluate_literal_int_expression(
        width, codegen.visible_global_integral_constant_bindings()
    )
    if bits is None:
        # ``sizeof`` and members of templates fold only once rendered.
        bits = codegen.evaluate_concrete_array_extent(
            codegen.format_array_extent(width)
        )
    return bits if isinstance(bits, int) and bits >= 0 else None


class BitFieldUnits:
    """The storage units of the bit-fields of a structure, as Clang places them."""

    def __init__(self):
        self.size = self.used = 0

    def add(self, size, bits):
        """Place a bit-field of a type of ``size`` bytes; whether it starts a unit, ``None`` for an unknown place."""
        if size not in _UNITS or bits is None or not 0 <= bits <= size * 8:
            return None
        if bits == 0:
            self.size = 0
            return False
        if self.size != size:
            if self.size and self.used < self.size * 8:
                return None
            self.size = 0
        starts = not self.size or self.used + bits > size * 8
        if starts:
            self.size, self.used = size, 0
        self.used += bits
        return starts

    def end(self, alignment):
        """End the last unit; whether a member with this ``alignment`` lies behind it, not in its free bytes."""
        behind = (
            not self.size or self.used > self.size * 8 - 8 or alignment >= self.size
        )
        self.size = 0
        return behind


class _Units:
    """The members of a structure as they are stored."""

    def __init__(self, codegen):
        self.codegen = codegen
        self.members = []
        self.units = BitFieldUnits()

    def add(self, vtype, width):
        """Place a bit-field; whether its place is known."""
        size, alignment = self.codegen.metal_concrete_type_layout(vtype) or (0, 0)
        starts = size == alignment and self.units.add(size, _bits(self.codegen, width))
        if starts:
            self.members.append(VariableNode(_UNITS[size], ""))
        return starts is not None

    def end(self, member):
        """Add a ``member`` that is no bit-field; whether its place is known."""
        _size, alignment = self.codegen.metal_struct_member_layout(member, set()) or (
            0,
            0,
        )
        self.members.append(member)
        return self.units.end(alignment)
