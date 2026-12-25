"""Bit-fields of CUDA and HIP structures, kept in the words that the compilers put them in.

``struct S { unsigned kind : 3, size : 13; float x; };`` stores ``kind`` and ``size`` in one ``unsigned`` ([class.bit]).
CrossGL has no bit-fields. :func:`lower_bit_fields` declares the word as a member, ``cgl_bits0``, reads a field with a
shift and a mask, and writes one by replacing its bits, so that a value too large for a field wraps as in C++ and a
buffer that the host fills is read where the host wrote it. The places are those of the Itanium C++ ABI on a
little-endian host: a field goes into the next free bits unless it would cross a boundary of its declared type.

What the words cannot express is refused: a run of fields with types of different sizes, a field next to a smaller
member that shares its word, an attribute that changes the packing, and an assignment to a field whose result is used.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

from ..common_ast import (
    AssignmentNode,
    BinaryOpNode,
    BlockNode,
    CaseNode,
    CastNode,
    DoWhileNode,
    ForNode,
    FunctionCallNode,
    FunctionNode,
    IfNode,
    InitializerListNode,
    MemberAccessNode,
    PostfixOpNode,
    RangeForNode,
    ReturnNode,
    StructNode,
    SwitchNode,
    UnaryOpNode,
    VariableNode,
    WhileNode,
)
from .array_extents import fold_integer_constant
from .buffer_layout_import import RecordAttributes
from .record_sizes import Layouts
from .record_types import type_words, walk

__all__ = ["lower_bit_fields"]

_LISTS = ("structs", "statements")
_WORDS = {
    1: "unsigned char",
    2: "unsigned short",
    4: "unsigned int",
    8: "unsigned long long",
}
_UNSIGNED = {
    *("bool", "size_t", "unsigned", "uint", "uint8_t", "uint16_t", "uint32_t"),
    *("uint64_t", "uchar", "ushort", "ulong", "ulonglong"),
}
_STATEMENTS = (
    *(BlockNode, CaseNode, DoWhileNode, ForNode, FunctionNode, IfNode),
    *(RangeForNode, SwitchNode, WhileNode),
)
_VALUES = {"condition", "expression", "value", "iterable", "params"}
_STEPS = {"++": "+", "--": "-"}


@dataclass(frozen=True)
class _Field:
    """The place of a bit-field: ``width`` bits from bit ``shift`` of the member ``word``, which has ``size`` bytes."""

    word: str
    size: int
    shift: int
    width: int
    vtype: str
    signed: bool


def bit_width(member, constants):
    """The width of the bit-field ``member``, ``None`` for another member and -1 when it is not a constant."""
    width = getattr(member, "bitfield_width", None)
    if width is None:
        return None
    value = fold_integer_constant(width, constants)
    value = value[0] if isinstance(value, tuple) else value
    return -1 if value is None else int(value)


def _is_signed(vtype, layouts):
    words = type_words(vtype).split()
    for _level in range(8):
        name = " ".join(words)
        if name in layouts.enums:
            words = layouts.enums[name].split()
        elif name in layouts.aliases:
            words = type_words(str(layouts.aliases[name].alias_type)).split()
        else:
            break
    return not _UNSIGNED & set(words)


class _BitFields:
    def __init__(self, program, types, refuse, language):
        self.program, self.types = program, types
        self.refuse, self.language = refuse, language
        self.layouts = Layouts(program)
        self.fields, self.order = {}, {}

    def run(self):
        records = [
            item
            for name in _LISTS
            for item in getattr(self.program, name, None) or []
            if isinstance(item, StructNode) and not getattr(item, "is_union", False)
        ]
        placed = {}
        for record in records:
            if not any(
                getattr(member, "bitfield_width", None) is not None
                for member in getattr(record, "members", None) or []
            ):
                continue
            reason = self.place(record, placed)
            if reason:
                self.refuse(
                    f"{self.language} structure '{record.name}' has bit-fields {reason}"
                )
        if not self.fields:
            return
        self.members = {
            str(record.name): [
                member
                for member in record.members or []
                if isinstance(member, VariableNode)
                and "static" not in (getattr(member, "qualifiers", None) or [])
            ]
            for record in records
        }
        self.names = {name for fields in self.fields.values() for name in fields}
        self.functions = [
            item
            for name in ("functions", "kernels", "statements")
            for item in getattr(self.program, name, None) or []
            if isinstance(item, FunctionNode) and item.body is not None
        ]
        for function in self.functions:
            self.function = function
            self.rewrite(function, True)
        for record, members in placed.items():
            record.members = members

    # Places ------------------------------------------------------------------------------------------------------
    def place(self, record, placed):
        """Find the words of the bit-fields of ``record``; return why there are none, or ``None``."""
        attributes = RecordAttributes.read(getattr(record, "attributes", None))
        if attributes.pack or attributes.unmodelled:
            return "and an attribute that changes how they are packed"
        fields, members, words = {}, [], 0
        end = 0  # in bits, from the start of the structure
        run = None  # the size of the words of the current run of fields
        for member in record.members or []:
            width = bit_width(member, self.layouts.constants)
            if width is None:
                if not isinstance(member, VariableNode) or "static" in (
                    getattr(member, "qualifiers", None) or []
                ):
                    members.append(member)
                    continue
                layout = self.layouts.member(member, attributes, (str(record.name),))
                if layout is None:
                    return "and a member of unknown size"
                size, aligned = layout
                if run is not None and end % (run * 8) and aligned < run:
                    return "and a member that shares a word with them"
                start = -(-end // (aligned * 8)) * aligned
                end, run = (start + size) * 8, None
                members.append(member)
                continue
            layout = self.layouts.layout(member.vtype)
            if width < 0 or layout is None or layout[0] not in _WORDS:
                return "of a width or type that is not known"
            size = layout[0]
            bits = size * 8
            if getattr(member, "value", None) is not None or width > bits:
                return "with a default value or more bits than their type"
            if width == 0:
                end = -(-end // bits) * bits
                continue
            if size == 1 and run is not None:
                size = run  # ``bool`` in a word of integers
                if end // 8 != (end + width - 1) // 8:
                    end = -(-end // 8) * 8
            elif run is not None and size != run:
                return "with types of different sizes in one run"
            elif end // bits != (end + width - 1) // bits:
                end = -(-end // bits) * bits
            bits = size * 8
            if run is None and end % bits:
                return "behind a smaller member that shares their word"
            if run is None or end % bits == 0 or words == 0:
                members.append(VariableNode(_WORDS[size], f"cgl_bits{words}"))
                words += 1
            run = size
            if str(member.name or ""):
                fields[str(member.name)] = _Field(
                    f"cgl_bits{words - 1}",
                    size,
                    end % bits,
                    width,
                    str(member.vtype),
                    _is_signed(str(member.vtype), self.layouts),
                )
            end += width
        self.fields[str(record.name)] = fields
        self.order[str(record.name)] = [
            str(member.name)
            for member in record.members or []
            if isinstance(member, VariableNode)
            and str(member.name or "")
            and "static" not in (getattr(member, "qualifiers", None) or [])
        ]
        placed[record] = members
        return None

    # Uses --------------------------------------------------------------------------------------------------------
    def record_of(self, text):
        """The structure with bit-fields, or with a member that has some, that ``text`` names."""
        name = type_words(str(text or "").split("[")[0]).replace("*", " ").strip()
        for _level in range(8):
            if name not in self.layouts.aliases:
                break
            name = type_words(str(self.layouts.aliases[name].alias_type))
        return name if name in self.members else None

    def field(self, node):
        """The bit-field that ``node`` names, or ``None``."""
        if not isinstance(node, MemberAccessNode) or str(node.member) not in self.names:
            return None
        vtype = self.types.type_of(node.object, self.function)
        if vtype is None:
            self.refuse(
                f"{self.language} member '{node.member}' in function '{self.function.name}' may be a bit-field of an "
                "object whose type is not known"
            )
            return None
        return self.fields.get(self.record_of(vtype), {}).get(str(node.member))

    def rewrite(self, node, statement=False):
        """``node`` with the uses of bit-fields below it, and itself, replaced."""
        if isinstance(node, list):
            node[:] = [self.rewrite(item, statement) for item in node]
            return node
        if isinstance(node, tuple):
            return tuple(self.rewrite(item, statement) for item in node)
        if isinstance(node, dict) or not hasattr(node, "__dict__"):
            return node
        written = self.written(node)
        if written is not None:
            return self.write(written, node, statement)
        field = self.field(node)
        if field is not None:
            return self.read(field, self.rewrite(node.object), node.is_pointer)
        self.initializers(node)
        inside = isinstance(node, _STATEMENTS)
        for name, value in list(vars(node).items()):
            if isinstance(value, (list, tuple)) or hasattr(value, "__dict__"):
                setattr(node, name, self.rewrite(value, inside and name not in _VALUES))
        return node

    def written(self, node):
        """The bit-field that ``node`` assigns to, steps or takes the address of, or ``None``."""
        if isinstance(node, AssignmentNode):
            return self.field(node.left)
        if isinstance(node, (UnaryOpNode, PostfixOpNode)):
            op = str(node.op).removesuffix("_POST")
            if op in _STEPS or op in ("post++", "post--", "&"):
                return self.field(node.operand)
        return None

    def read(self, field, target, is_pointer):
        """The value of ``field``: an ``int`` where ``int`` holds each of its values ([conv.prom]p3)."""
        word = MemberAccessNode(target, field.word, is_pointer)
        if field.vtype.split()[-1] == "bool":
            shifted = BinaryOpNode(word, ">>", str(field.shift))
            return BinaryOpNode(BinaryOpNode(shifted, "&", "1"), "!=", "0")
        vtype = field.vtype
        if field.width < 32 + field.signed and not self.is_enum(vtype):
            vtype = "int"
        if not field.signed:
            shifted = (
                BinaryOpNode(word, ">>", str(field.shift)) if field.shift else word
            )
            return CastNode(
                vtype, BinaryOpNode(shifted, "&", self.mask(field, field.width))
            )
        # The upper bits take the sign of the field.
        wide = 64 if field.size == 8 else 32
        moved = CastNode("unsigned long long" if wide == 64 else "unsigned int", word)
        up = wide - field.shift - field.width
        moved = CastNode(
            "long long" if wide == 64 else "int", BinaryOpNode(moved, "<<", str(up))
        )
        return CastNode(vtype, BinaryOpNode(moved, ">>", str(wide - field.width)))

    def is_enum(self, vtype):
        """Whether ``vtype`` names an enumeration, whose bit-fields keep their type."""
        name = type_words(vtype)
        for _level in range(8):
            if name not in self.layouts.aliases:
                break
            name = type_words(str(self.layouts.aliases[name].alias_type))
        return name in self.layouts.enums

    @staticmethod
    def mask(field, width, shift=0):
        return f"{hex(((1 << width) - 1) << shift)}{'ull' if field.size == 8 else 'u'}"

    def bits(self, field, value):
        """``value`` in the bits of ``field``."""
        word = "unsigned long long" if field.size == 8 else "unsigned int"
        if field.vtype.split()[-1] == "bool":
            value = CastNode("bool", value)
        elif field.signed or not isinstance(value, str):
            value = (
                CastNode("long long" if field.size == 8 else "int", value)
                if (field.signed)
                else value
            )
        masked = BinaryOpNode(CastNode(word, value), "&", self.mask(field, field.width))
        return BinaryOpNode(masked, "<<", str(field.shift)) if field.shift else masked

    def write(self, field, node, statement):
        target = node.left if isinstance(node, AssignmentNode) else node.operand
        op = str(getattr(node, "operator", None) or getattr(node, "op", ""))
        where = f"bit-field '{target.member}' in function '{self.function.name}'"
        if op == "&" or not statement:
            self.refuse(
                f"{self.language} {where} is "
                + (
                    "used through its address"
                    if op == "&"
                    else "assigned and used in one expression"
                )
            )
            return node
        if any(
            isinstance(item, (AssignmentNode, FunctionCallNode, PostfixOpNode))
            or (isinstance(item, UnaryOpNode) and str(item.op)[:2] in _STEPS)
            for item in walk(target.object)
        ):
            self.refuse(
                f"{self.language} {where} is assigned through an object that a call or an assignment gives"
            )
            return node
        place = self.rewrite(target.object)
        old = self.read(field, copy.deepcopy(place), target.is_pointer)
        if isinstance(node, AssignmentNode):
            value = self.rewrite(node.right)
            if op != "=":
                value = BinaryOpNode(old, op[:-1], value)
        else:
            step = next(sign for name, sign in _STEPS.items() if name in op)
            value = BinaryOpNode(old, step, "1")
        word = MemberAccessNode(place, field.word, target.is_pointer)
        kept = (1 << field.size * 8) - 1 - (((1 << field.width) - 1) << field.shift)
        suffix = "ull" if field.size == 8 else "u"
        rest = BinaryOpNode(copy.deepcopy(word), "&", f"{hex(kept)}{suffix}")
        return AssignmentNode(word, BinaryOpNode(rest, "|", self.bits(field, value)))

    # Initializers ------------------------------------------------------------------------------------------------
    def initializers(self, node):
        """Put the values that a list gives to bit-fields into their words."""
        if isinstance(node, VariableNode) and node.value is not None:
            self.fill(node.value, str(node.vtype))
        elif isinstance(node, ReturnNode) and isinstance(
            node.value, InitializerListNode
        ):
            self.fill(node.value, str(self.function.return_type))
        elif isinstance(node, AssignmentNode) and isinstance(
            node.right, InitializerListNode
        ):
            self.fill(node.right, self.types.type_of(node.left, self.function))
        elif isinstance(node, CastNode) and isinstance(
            node.expression, InitializerListNode
        ):
            self.fill(node.expression, str(node.target_type))
        elif isinstance(node, FunctionCallNode) and isinstance(node.name, str):
            record = self.record_of(node.name)
            if record is not None and node.args:
                values = InitializerListNode(list(node.args))
                self.fill(values, record)
                node.args = values.elements

    def fill(self, values, vtype):
        if not isinstance(values, InitializerListNode) or not values.elements:
            return
        if "[" in str(vtype):
            head, _, tail = str(vtype).partition("[")
            inner = head + tail.partition("]")[2]
            for item in values.elements:
                self.fill(item, inner)
            return
        record = self.record_of(vtype)
        if record is None or "*" in str(vtype):
            return
        fields = self.fields.get(record)
        if fields is None:
            for item, member in zip(values.elements, self.members[record]):
                self.fill(item, str(member.vtype))
            return
        if any(
            hasattr(item, "designators") or hasattr(item, "designator")
            for item in values.elements
        ):
            self.refuse(
                f"{self.language} function '{self.function.name}' initializes bit-fields of '{record}' by name"
            )
            return
        made, words = [], {}
        given = dict(zip(self.order[record], values.elements))
        types = {str(member.name): str(member.vtype) for member in self.members[record]}
        for name in self.order[record]:
            field = fields.get(name)
            if field is None:
                if name in given:
                    self.fill(given[name], types[name])
                    made.append(given[name])
                continue
            if field.word not in words:
                if name not in given:
                    break
                words[field.word] = len(made)
                made.append(None)
            if name in given:
                value = self.bits(field, given[name])
                index = words[field.word]
                made[index] = (
                    value
                    if made[index] is None
                    else BinaryOpNode(made[index], "|", value)
                )
        values.elements[:] = made


def lower_bit_fields(program, types, refuse, language="CUDA"):
    """Replace the bit-fields of the structures of ``program``; ``types`` is a ``TypeReader`` for it."""
    _BitFields(program, types, refuse, language).run()
