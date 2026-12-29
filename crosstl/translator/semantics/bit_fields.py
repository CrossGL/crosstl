"""Bit-field structure members, packed into the integers that store them.

A CrossGL structure member may have a width in bits, as in C++, HLSL 2021 and Slang::

    struct Packed { uint low : 5; uint high : 27; }

No two targets agree on bit-fields (GLSL, WGSL, SPIR-V and Rust have none), so :func:`lower_bit_fields` writes the
storage the source languages use, one unsigned member per storage unit, and turns each access into shifts and masks
of it. ``p.low`` is ``p.bits0 & 31`` and ``p.low = 33`` stores 1, on every target.

Storage. Consecutive bit-fields fill a unit of their type's size from its lowest bit. A bit-field that does not fit
in the rest of the unit starts the next one, and so does the member after an unnamed ``uint : 0``; any other unnamed
bit-field leaves its bits unused. DXC, slangc and the Itanium C++ ABI (Clang and nvcc on Linux, Metal) place
bit-fields of one type size this way. They differ where sizes mix, so a run of bit-fields of several type sizes, and a
smaller member that C++ would place inside a partly used unit, are refused unless a ``: 0`` member ends the unit. A
``bool`` bit-field takes a 32-bit unit, as a ``bool`` member does in HLSL, or one of ``@bit_unit(8)`` bits, as in Metal.

Values. A write converts to the member's type and keeps the low bits; a signed member sign-extends when it is read.
An initializer packs the values of a unit's members into one. An assignment, ``++`` or ``--`` of a bit-field reads and
writes its unit, so it has to be a statement of its own (or the ``init`` or ``update`` of a ``for`` loop); the target
of a chained assignment (``a.x = b.y = 1``) is read back for the next one. :class:`BitFieldUnsupportedError` refuses a
use that has no such form: the value of another assignment to a bit-field, and a bit-field passed to an ``out``
parameter or an atomic operation, or one whose address is taken.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .enum_values import scalar_enums
from .hub_types import (
    INT32,
    call_name,
    element_type_node,
    iter_functions,
    iter_structs,
    type_from_node,
)
from .implicit_lod import _span
from .integral_types import ProgramTypeAliases
from .rewrite import child_slot_list, clone, get_child, is_pure, set_child
from .scoped_walk import ScopedWalker, parameter_type, program_stages

__all__ = ["BitFieldUnsupportedError", "lower_bit_fields"]

_UNSIGNED = {8: "uint8_t", 16: "uint16_t", 32: "uint", 64: "uint64_t"}
_SIGNED = {8: "int8_t", 16: "int16_t", 32: "int", 64: "int64_t"}
_WRITTEN = frozenset({"out", "inout"})
# Types whose members are those of the structure they hold.
_VALUE_WRAPPERS = frozenset({"ptr", "ConstantBuffer", "TextureBuffer"})
# Built-ins that write through one of their arguments; an atomic operation writes its first one, and HLSL's
# Interlocked functions may take one more for the original value.
_WRITING_BUILTINS = frozenset(
    {
        "GetDimensions",
        "frexp",
        "imulExtended",
        "modf",
        "sincos",
        "uaddCarry",
        "umulExtended",
        "usubBorrow",
    }
)
_ATOMIC_PREFIXES = ("atomic", "Atomic")
_MEMBER_ACCESSES = (A.MemberAccessNode, A.PointerAccessNode)
_LOOP_HEADER_FIELDS = frozenset({"init", "update"})
_STATEMENT_FIELDS = frozenset(
    {"statements", "body", "then_branch", "else_branch", "else_if_bodies"}
)


class BitFieldUnsupportedError(TranslationDiagnostic):
    """A bit-field, or a use of one, that has no lowering to its storage unit."""

    code = f"{CODE_PREFIX}bit-field-unsupported"

    def __init__(self, target, reason, node=None):
        super().__init__(
            reason, span=_span(getattr(node, "source_location", None)), target=target
        )


class _Field:
    """One named bit-field: the unit that stores it, its lowest bit there, and its width."""

    def __init__(self, member, value_type, unit, offset, width):
        self.name = member.name
        self.type_node = member.member_type
        self.kind = value_type
        self.unit = unit
        self.offset = offset
        self.width = width


class _Unit:
    """One storage unit: an unsigned member of ``bits`` bits holding the bit-fields ``fields``."""

    def __init__(self, name, bits):
        self.name = name
        self.bits = bits
        self.used = 0
        self.fields = []

    @property
    def word_bits(self):
        """The width its shifts and masks are computed at."""
        return 64 if self.bits == 64 else 32

    @property
    def is_full(self):
        return sum(field.width for field in self.fields) == self.bits


class _Layout:
    """A structure's members after packing: each :class:`_Unit`, and each other member as declared."""

    def __init__(self, struct):
        self.name = struct.name
        self.slots = []
        self.fields = {}
        # The declared members an initializer has a value for, in order.
        self.declared = []


def lower_bit_fields(program, target) -> int:
    """Pack the bit-fields of ``program``'s structures and rewrite their uses; returns the structures changed."""
    if not isinstance(program, A.ShaderNode):
        return 0
    structs = [
        struct
        for struct in iter_structs(program)
        if any(_has_width(member) for member in getattr(struct, "members", None) or [])
    ]
    if not structs:
        return 0
    planner = _Planner(program, target)
    layouts = {struct.name: planner.layout(struct) for struct in structs}
    # The accesses are rewritten first: their types come from the members as declared.
    _AccessLowering(program, target, layouts, planner).run_all()
    for struct in structs:
        struct.members[:] = [
            (
                A.StructMemberNode(slot.name, A.PrimitiveType(_UNSIGNED[slot.bits]))
                if isinstance(slot, _Unit)
                else slot
            )
            for slot in layouts[struct.name].slots
        ]
    return len(structs)


def _has_width(member):
    return getattr(member, "bit_width", None) is not None


def _bit_unit(member):
    """The bits that a ``@bit_unit`` attribute of ``member`` names, or ``None``, and its other attributes."""
    others, bits = [], None
    for attribute in member.attributes or []:
        number = getattr((attribute.arguments or [None])[0], "value", None)
        if attribute.name == "bit_unit" and number in _UNSIGNED:
            bits = number
        else:
            others.append(attribute)
    return bits, others


class _Planner:
    """Places the bit-fields of a structure into storage units."""

    def __init__(self, program, target):
        self.target = target
        self.aliases = ProgramTypeAliases(program)
        self.structs = {struct.name: struct for struct in iter_structs(program)}
        self.enums = {enum.name: enum for enum in scalar_enums(program)}
        self.constants = {
            constant.name: constant.value
            for constant in getattr(program, "constants", None) or []
        }

    def refuse(self, reason, node=None):
        raise BitFieldUnsupportedError(self.target, reason, node)

    def layout(self, struct):
        if getattr(struct, "is_cbuffer", False):
            self.refuse(
                f"the constant buffer {struct.name!r} declares a bit-field; declare it in a structure and the "
                "structure in the constant buffer",
                struct,
            )
        layout = _Layout(struct)
        taken = {getattr(member, "name", None) for member in struct.members}
        unit = None
        for member in struct.members:
            if not _has_width(member):
                if unit is not None:
                    self.check_following(struct, unit, member)
                unit = None
                layout.slots.append(member)
                if isinstance(member, A.StructMemberNode):
                    layout.declared.append(member)
                continue
            value_type, bits = self.value_type(struct, member)
            width = self.width(struct, member, bits)
            if width == 0:
                unit = None
                continue
            if unit is not None and unit.used == unit.bits:
                unit = None
            if unit is not None and unit.bits != bits:
                self.refuse(
                    f"structure {struct.name!r} mixes bit-fields of {unit.bits}-bit and {bits}-bit types, which "
                    "compilers place differently; a member ': 0' between them ends the storage unit",
                    member,
                )
            if unit is None or unit.used + width > bits:
                unit = _Unit(self.unit_name(taken), bits)
                layout.slots.append(unit)
            if member.name is not None:
                field = _Field(member, value_type, unit, unit.used, width)
                unit.fields.append(field)
                layout.fields[member.name] = field
                layout.declared.append(member)
            unit.used += width
        return layout

    @staticmethod
    def unit_name(taken):
        index = 0
        while f"bits{index}" in taken:
            index += 1
        taken.add(f"bits{index}")
        return f"bits{index}"

    def value_type(self, struct, member):
        """The kind of a bit-field's value (``i``, ``u`` or ``b``) and the bits of its storage unit."""
        what = (
            f"bit-field {member.name!r}"
            if member.name
            else "an unnamed bit-field of structure"
        )
        if member.name:
            what += " of structure"
        what += f" {struct.name!r}"
        unit_bits, attributes = _bit_unit(member)
        if attributes or member.default_value is not None:
            self.refuse(
                f"{what} has an attribute or a default value, which its storage unit cannot carry",
                member,
            )
        declared = self.aliases.resolve_type(member.member_type)
        enum = self.enums.get(getattr(declared, "name", None))
        if enum is not None:
            declared = enum.underlying_type or A.PrimitiveType("int")
        value_type = type_from_node(declared)
        if (
            value_type is None
            or value_type.lanes != 1
            or value_type.kind not in {"i", "u", "b"}
        ):
            self.refuse(f"{what} is not of an integer type", member)
        if value_type.kind == "b":
            return "b", unit_bits or 32
        return value_type.kind, value_type.bits

    def width(self, struct, member, bits):
        width = self.constant(member.bit_width)
        if width is None or width < 0 or width > bits or (width == 0) and member.name:
            self.refuse(
                f"the width of bit-field {member.name!r} of structure {struct.name!r} has to be a constant from 1 "
                f"to {bits}",
                member,
            )
        return width

    def constant(self, node, depth=0):
        if isinstance(node, A.LiteralNode):
            value = node.value
            if isinstance(value, str):
                try:
                    value = int(value.rstrip("uUlL"), 0)
                except ValueError:
                    return None
            return value if type(value) is int else None
        if isinstance(node, A.IdentifierNode) and depth < 32:
            return self.constant(self.constants.get(node.name), depth + 1)
        return None

    def check_following(self, struct, unit, member):
        """Refuse ``member`` when C++ would place it in the bytes that ``unit``'s bit-fields leave free."""
        alignment = self.alignment(getattr(member, "member_type", None))
        used = (unit.used + 7) // 8
        if -(-used // alignment) * alignment < unit.bits // 8:
            self.refuse(
                f"member {getattr(member, 'name', None)!r} of structure {struct.name!r} follows bit-fields that "
                "leave room for it in their storage unit, where compilers place it differently; a member ': 0' "
                "before it ends the unit",
                member,
            )

    def alignment(self, type_node, stack=()):
        """The bytes a member's address is a multiple of under every layout: its smallest scalar's size."""
        type_node = self.aliases.resolve_type(type_node)
        while isinstance(type_node, A.ArrayType):
            type_node = self.aliases.resolve_type(type_node.element_type)
        value_type = type_from_node(type_node)
        if value_type is not None:
            return max(1, value_type.bits // 8) if value_type.kind != "b" else 4
        name = getattr(type_node, "name", None)
        struct = self.structs.get(name)
        if struct is None or name in stack:
            return 4
        return max(
            (
                self.alignment(getattr(member, "member_type", None), (*stack, name))
                for member in struct.members
                if isinstance(member, A.StructMemberNode)
            ),
            default=1,
        )


# Expressions ----------------------------------------------------------------------------------------------------
def _name(node):
    return A.IdentifierNode(node)


def _call(name, *arguments):
    return A.FunctionCallNode(_name(name), list(arguments))


def _object(access):
    """The object of a member access: ``p`` in ``p.low`` and in ``p->low``."""
    if isinstance(access, A.PointerAccessNode):
        return access.pointer_expr
    return access.object_expr


def _set_object(access, value):
    field = "pointer_expr" if isinstance(access, A.PointerAccessNode) else "object_expr"
    set_child(access, field, None, value)


def _word(access, field):
    """The unit that stores ``field``, read or written where ``access`` names the bit-field."""
    return type(access)(_object(access), field.unit.name)


def _binary(left, op, right):
    return A.BinaryOpNode(left, op, right)


def _unsigned(value, bits=32):
    return A.LiteralNode(value, A.PrimitiveType(_UNSIGNED[bits]))


def _literal_integer(node):
    """The integer a literal, or a negated one, spells, or ``None``."""
    if (
        isinstance(node, A.UnaryOpNode)
        and node.op == "-"
        and not getattr(node, "is_postfix", False)
    ):
        value = _literal_integer(node.operand)
        return None if value is None else -value
    if not isinstance(node, A.LiteralNode):
        return None
    value = node.value
    if isinstance(value, str):
        try:
            value = int(value.rstrip("uUlL"), 0)
        except ValueError:
            return None
    return int(value) if isinstance(value, (bool, int)) else None


def _read(access, field):
    """The value of the bit-field ``field`` that ``access`` names."""
    unit = field.unit
    bits = unit.word_bits
    word = _word(access, field)
    if unit.bits < bits:
        word = _call("uint", word)
    if field.kind == "i":
        left = bits - field.offset - field.width
        if left:
            word = _binary(word, "<<", _unsigned(left))
        value = _call(_SIGNED[bits], word)
        if field.width < bits:
            value = _binary(value, ">>", _unsigned(bits - field.width))
    else:
        value = word
        if field.offset:
            value = _binary(value, ">>", _unsigned(field.offset))
        if field.offset + field.width < unit.bits:
            value = _binary(value, "&", _unsigned((1 << field.width) - 1, bits))
        if field.kind == "b":
            return _binary(value, "!=", _unsigned(0))
    declared = getattr(field.type_node, "name", None)
    if declared in {"uint", "int"} or not isinstance(declared, str):
        return value
    return _call(declared, value)


def _placed(value, field, value_type):
    """``value`` converted to ``field``'s type, cut to its width and moved to its bits, as ``(constant, node)``."""
    unit = field.unit
    bits = unit.word_bits
    mask = (1 << field.width) - 1
    constant = _literal_integer(value)
    if constant is not None:
        if field.kind == "b":
            constant = int(constant != 0)
        return (constant & mask) << field.offset, None
    word = _UNSIGNED[bits]
    if field.kind == "b":
        if value_type is None or value_type.kind != "b":
            value = _call("bool", value)
        value = _call(word, value)
    elif field.kind == "i" and (value_type is None or value_type.kind == "f"):
        # A negative floating-point value has no unsigned conversion.
        value = _call(word, _call(_SIGNED[bits], value))
    elif value_type is None or (value_type.kind, value_type.bits) != ("u", bits):
        value = _call(word, value)
    # The shift drops the high bits of a member that ends its word.
    if field.kind != "b" and field.offset + field.width < bits:
        value = _binary(value, "&", _unsigned(mask, bits))
    if field.offset:
        value = _binary(value, "<<", _unsigned(field.offset))
    return 0, value


def _joined(unit, constant, nodes):
    """The unit holding the bits ``constant`` and those of ``nodes``, in the unit's type."""
    parts = list(nodes)
    if constant or not parts:
        parts.append(_unsigned(constant, unit.word_bits))
    value = parts[0]
    for part in parts[1:]:
        value = _binary(value, "|", part)
    return value if unit.bits == unit.word_bits else _call(_UNSIGNED[unit.bits], value)


def _type_node(value_type):
    """The declared type of a scalar value of type ``value_type``, or ``None``."""
    if value_type is None or value_type.lanes != 1:
        return None
    if value_type.kind == "b":
        return A.PrimitiveType("bool")
    names = {
        "u": _UNSIGNED,
        "i": _SIGNED,
        "f": {16: "float16", 32: "float", 64: "double"},
    }
    name = names[value_type.kind].get(value_type.bits)
    return None if name is None else A.PrimitiveType(name)


def _is_zero(node):
    return isinstance(node, A.LiteralNode) and _number(node) == 0


def _number(node):
    try:
        return float(str(node.value).rstrip("uUlLfFhH"))
    except ValueError:
        return None


class _AccessLowering(ScopedWalker):
    """Rewrites every use of a bit-field in the program's functions and initial values."""

    def __init__(self, program, target, layouts, planner):
        super().__init__(program)
        self.target = target
        self.layouts = layouts
        self.planner = planner
        self.refuse = planner.refuse
        self.members = {name for layout in layouts.values() for name in layout.fields}
        self.holding = self.holding_structs()
        self.written_parameters = {}
        self.parameter_types = {}
        for function in iter_functions(program):
            parameters = function.parameters or []
            written = [
                bool(
                    {str(q).lower() for q in getattr(p, "qualifiers", None) or []}
                    & _WRITTEN
                )
                for p in parameters
            ]
            self.written_parameters.setdefault(function.name, []).append(written)
            self.parameter_types.setdefault(function.name, []).append(
                [
                    getattr(p, "param_type", None) or getattr(p, "var_type", None)
                    for p in parameters
                ]
            )
        self.return_type = None
        self.locals = set()
        self.temporaries = 0
        for name, layout in layouts.items():
            # The types of rewritten expressions are inferred too.
            for slot in layout.slots:
                if isinstance(slot, _Unit):
                    unit_type = A.PrimitiveType(_UNSIGNED[slot.bits])
                    self.scope.structs[name][slot.name] = unit_type

    def holding_structs(self):
        """The structures that hold a bit-field, directly or in a member."""
        holding = set(self.layouts)
        changed = True
        while changed:
            changed = False
            for name, struct in self.planner.structs.items():
                if name in holding:
                    continue
                if any(
                    self.struct_name(getattr(member, "member_type", None), True)
                    in holding
                    for member in getattr(struct, "members", None) or []
                ):
                    holding.add(name)
                    changed = True
        return holding

    # Types ------------------------------------------------------------------------------------------------------
    def struct_name(self, type_node, through_arrays=False):
        """The structure a type names, through references, pointers and (when asked) arrays."""
        type_node = self.planner.aliases.resolve_type(type_node)
        while True:
            if isinstance(type_node, A.ReferenceType):
                inner = type_node.referenced_type
            elif isinstance(type_node, A.PointerType):
                inner = type_node.pointee_type
            elif through_arrays and isinstance(type_node, A.ArrayType):
                inner = type_node.element_type
            elif (
                isinstance(type_node, A.NamedType)
                and type_node.name in _VALUE_WRAPPERS
                and type_node.generic_args
            ):
                inner = type_node.generic_args[0]
            else:
                break
            type_node = self.planner.aliases.resolve_type(inner)
        name = getattr(type_node, "name", None)
        return name if name in self.planner.structs else None

    def type_of(self, node):
        """The declared type of a structure-valued expression, or ``None`` when it is not known."""
        scope = self.scope
        if isinstance(node, A.FunctionCallNode):
            name = str(call_name(node) or "").split("<", 1)[0]
            if name in self.planner.structs:
                return A.NamedType(name)
            if isinstance(node.function, _MEMBER_ACCESSES):
                # A structured buffer's Load, Consume and the like return its element.
                return element_type_node(self.type_of(_object(node.function)))
            returned = scope.functions.get(name)
            if returned is None and node.arguments and name.startswith("buffer_"):
                return element_type_node(self.type_of(node.arguments[0]))
            return returned
        if isinstance(node, A.UnaryOpNode) and node.op == "*":
            pointer = self.planner.aliases.resolve_type(self.type_of(node.operand))
            return element_type_node(pointer)
        if isinstance(node, A.TernaryOpNode):
            return self.type_of(node.true_expr)
        if isinstance(node, A.AssignmentNode):
            return self.type_of(node.target)
        if isinstance(node, A.ConstructorNode):
            return node.constructor_type
        if isinstance(node, A.CastNode):
            return node.target_type
        if isinstance(node, A.ArrayAccessNode):
            base = self.planner.aliases.resolve_type(self.type_of(node.array_expr))
            return element_type_node(base) if base is not None else None
        if isinstance(node, _MEMBER_ACCESSES):
            name = self.struct_name(self.type_of(_object(node)))
            return scope.structs.get(name, {}).get(node.member)
        return scope.node_type(node)

    def field(self, node):
        """The bit-field a member access names, or ``None``."""
        if not isinstance(node, _MEMBER_ACCESSES) or node.member not in self.members:
            return None
        declared = self.type_of(_object(node))
        name = self.struct_name(declared)
        if name is not None:
            layout = self.layouts.get(name)
            return layout.fields.get(node.member) if layout is not None else None
        if declared is None and self.scope.infer(_object(node)) is None:
            self.refuse(
                f"the type of the object of '.{node.member}', which a structure declares as a bit-field, is not "
                "known",
                node,
            )
        return None

    # The program ------------------------------------------------------------------------------------------------
    def run_all(self):
        self.run_program()
        owners = [(self.program, "global_variables", "constants")]
        owners += [
            (stage, "local_variables", None) for stage in program_stages(self.program)
        ]
        for owner, *fields in owners:
            for field in filter(None, fields):
                for variable in getattr(owner, field, None) or []:
                    self.initial_value(variable)

    def run(self, function, stage):
        self.return_type = getattr(function, "return_type", None)
        # The names of values that belong to one call; a reference or pointer may name another value.
        self.locals = {
            parameter.name
            for parameter in function.parameters or []
            if not isinstance(
                parameter_type(parameter), (A.ReferenceType, A.PointerType)
            )
        }
        super().run(function, stage)

    def initial_value(self, variable):
        for field in ("initial_value", "value"):
            value = getattr(variable, field, None)
            if isinstance(value, A.ASTNode):
                declared = getattr(variable, "var_type", None) or getattr(
                    variable, "const_type", None
                )
                holder = A.ExpressionStatementNode(value)
                self.lower_children(holder)
                set_child(
                    variable,
                    field,
                    None,
                    self.initializer(holder.expression, declared),
                )
                return

    def _walk(self, node):
        if node is None or isinstance(node, (A.FunctionNode, A.StructNode)):
            return
        scoped = isinstance(node, (A.BlockNode, A.ForNode))
        if scoped:
            self.scope.push()
        self.lower_children(node)
        if isinstance(node, A.VariableNode):
            if isinstance(node.initial_value, A.ASTNode):
                value = self.initializer(node.initial_value, node.var_type)
                set_child(node, "initial_value", None, value)
            self.scope.declare(node.name, node.var_type)
            if not isinstance(node.var_type, (A.ReferenceType, A.PointerType)):
                self.locals.add(node.name)
        elif isinstance(node, A.ReturnNode) and isinstance(node.value, A.ASTNode):
            value = self.initializer(node.value, self.return_type)
            set_child(node, "value", None, value)
        if scoped:
            self.scope.pop()

    def lower_children(self, node):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            header = isinstance(node, A.ForNode) and field in _LOOP_HEADER_FIELDS
            lowered = self.lowered(child, header or field in _STATEMENT_FIELDS)
            if lowered is not child:
                if header and isinstance(lowered, A.BlockNode):
                    self.refuse(
                        "a 'for' loop header assigns a bit-field in a form that takes several statements",
                        child,
                    )
                set_child(node, field, key, lowered)

    def lowered(self, node, statement=False):
        """``node`` with its uses of bit-fields rewritten: itself, or what takes its place."""
        if isinstance(node, A.ExpressionStatementNode):
            expression = self.lowered(node.expression, statement=True)
            if isinstance(expression, A.BlockNode):
                return expression
            if expression is not node.expression:
                set_child(node, "expression", None, expression)
            return node
        if isinstance(node, A.AssignmentNode):
            return self.assignment(node, statement)
        if isinstance(node, A.UnaryOpNode) and node.op in {"++", "--", "&"}:
            return self.place_operator(node, statement)
        if isinstance(node, A.FunctionCallNode):
            return self.call(node)
        if isinstance(node, A.ConstructorNode):
            self._walk(node)
            return self.constructor(node)
        if isinstance(node, A.StructPatternNode) and node.type_name in self.layouts:
            self.refuse(
                f"a pattern matches the bit-fields of structure {node.type_name!r}",
                node,
            )
        if isinstance(node, A.BinaryOpNode) and node.op in {"==", "!="}:
            self.check_equality(node)
        if isinstance(node, A.CommaExpressionNode):
            return self.comma(node, statement)
        field = self.field(node)
        self._walk(node)
        return _read(node, field) if field is not None else node

    def comma(self, node, statement):
        """The operands of a comma expression; the value of each but the last is not used."""
        last = len(node.expressions) - 1
        for index, operand in enumerate(node.expressions):
            lowered = self.lowered(operand, statement or index != last)
            if isinstance(lowered, A.BlockNode):
                self.refuse(
                    "a comma expression assigns a bit-field in a form that takes several statements",
                    node,
                )
            node.expressions[index] = lowered
        return node

    def check_equality(self, node):
        for operand in (node.left, node.right):
            name = self.struct_name(self.type_of(operand), True)
            for held in self.held_layouts(name):
                units = [slot for slot in held.slots if isinstance(slot, _Unit)]
                if not all(unit.is_full for unit in units):
                    self.refuse(
                        f"a comparison of structure {name!r} reads bits that no bit-field of {held.name!r} uses",
                        node,
                    )

    def held_layouts(self, name, stack=()):
        if name not in self.holding or name in stack:
            return
        if name in self.layouts:
            yield self.layouts[name]
        for member in self.planner.structs[name].members:
            inner = self.struct_name(getattr(member, "member_type", None), True)
            yield from self.held_layouts(inner, (*stack, name))

    # Writes -----------------------------------------------------------------------------------------------------
    def place(self, node):
        """Rewrite the indices of a written place, which itself is not a bit-field or a part of one."""
        inner = node
        while True:
            if self.field(inner) is not None:
                self.refuse(
                    f"bit-field {inner.member!r} is written in a form other than an assignment to it",
                    node,
                )
            if isinstance(inner, _MEMBER_ACCESSES):
                inner = _object(inner)
            elif isinstance(inner, A.ArrayAccessNode):
                inner = inner.array_expr
            elif isinstance(inner, A.SwizzleNode):
                inner = inner.vector_expr
            else:
                break
        return self.lowered(node)

    def assignment(self, node, statement):
        operator = getattr(node, "operator", "=") or "="
        field = self.field(node.target)
        if field is None:
            declared = self.type_of(node.target)
            set_child(node, "target", None, self.place(node.target))
            value = node.value
            if operator == "=" and statement and self.assigns_bit_field(value):
                return self.chain(node, None)
            value = self.initializer(self.lowered(value), declared)
            set_child(node, "value", None, value)
            return node
        if not statement:
            self.refuse_value(node.target)
        if operator == "=" and self.assigns_bit_field(node.value):
            return self.chain(node, field)
        value_type = self.scope.infer(node.value)
        value = self.lowered(node.value)
        prelude = self.stable_object(node.target, value)
        if field.width < field.unit.bits and self.may_write(value, node.target):
            # The unit's other bits are read after the value is computed, as the source reads them.
            name = self.fresh_name("value")
            declared = field.type_node if operator == "=" else _type_node(value_type)
            if declared is None:
                self.refuse(
                    f"the type of the value combined with bit-field {node.target.member!r} is not known",
                    node,
                )
            prelude.append(A.VariableNode(name, clone(declared), value))
            value = _name(name)
            value_type = type_from_node(self.planner.aliases.resolve_type(declared))
        if operator != "=":
            value = self.combined(node.target, field, operator[:-1], value, value_type)
            value_type = None
        return self.store(node.target, field, value, value_type, prelude)

    def combined(self, access, field, operator, value, value_type):
        """The value a compound assignment stores in ``field``."""
        current = _read(clone(access), field)
        if field.kind == "b":
            # C and HLSL compute with the integers 0 and 1.
            current = _call("uint", current)
            if value_type is None or value_type.kind == "b":
                value = _call("uint", value)
        return _binary(current, operator, value)

    def assigns_bit_field(self, node):
        return (
            isinstance(node, A.AssignmentNode) and self.field(node.target) is not None
        )

    def chain(self, node, field):
        """``target = place = value`` as two statements; the second reads the bit-field ``place`` back."""
        target, inner = node.target, node.value
        if not (is_pure(inner.target) and is_pure(target)):
            self.refuse_value(inner.target)
        read = clone(inner.target)
        first = self.lowered(A.ExpressionStatementNode(inner))
        if field is None:
            second = A.AssignmentNode(target, self.lowered(read), "=")
        else:
            second = self.assignment(A.AssignmentNode(target, read, "="), True)
        if not isinstance(second, A.BlockNode):
            second = A.ExpressionStatementNode(second)
        return A.BlockNode([first, second])

    def place_operator(self, node, statement):
        field = self.field(node.operand)
        if field is None:
            set_child(node, "operand", None, self.place(node.operand))
            return node
        if node.op == "&":
            self.refuse(
                f"the address of bit-field {field.name!r} is taken",
                node,
            )
        if not statement:
            self.refuse_value(node.operand)
        one = A.LiteralNode(1, A.PrimitiveType("int"))
        prelude = self.stable_object(node.operand, one)
        value = self.combined(node.operand, field, node.op[0], one, INT32)
        return self.store(node.operand, field, value, None, prelude)

    def refuse_value(self, place):
        self.refuse(
            f"the value of an assignment to bit-field {place.member!r} is used; assign it in a statement of its own",
            place,
        )

    def stable_object(self, access, value):
        """Lower the object ``access`` writes to, so that it can be named twice; returns the declarations it needs.

        An index with side effects, such as a call or ``count++``, moves into a variable declared before the
        assignment.
        """
        prelude = []
        lowered = self.lowered(_object(access))
        _set_object(access, lowered)
        inner = lowered
        while not is_pure(inner):
            if isinstance(inner, A.ArrayAccessNode):
                if not is_pure(inner.index_expr):
                    index_type = self.scope.infer(inner.index_expr)
                    if index_type is None or index_type.lanes != 1:
                        break
                    name = self.fresh_name("index")
                    declared = A.PrimitiveType(
                        "uint" if index_type.kind == "u" else "int"
                    )
                    prelude.insert(0, A.VariableNode(name, declared, inner.index_expr))
                    set_child(inner, "index_expr", None, _name(name))
                inner = inner.array_expr
            elif isinstance(inner, _MEMBER_ACCESSES):
                inner = _object(inner)
            elif isinstance(inner, A.UnaryOpNode) and inner.op == "*":
                inner = inner.operand
            else:
                break
        if not is_pure(lowered) or (prelude and not is_pure(value)):
            self.refuse(
                f"bit-field {access.member!r} is assigned through an expression with side effects; store its index "
                "in a variable first",
                access,
            )
        return prelude

    def may_write(self, value, access):
        """Whether computing ``value`` may change the unit that ``access`` names."""
        root = access
        while isinstance(root, (*_MEMBER_ACCESSES, A.ArrayAccessNode)):
            root = (
                root.array_expr
                if isinstance(root, A.ArrayAccessNode)
                else _object(root)
            )
        local = isinstance(root, A.IdentifierNode) and root.name in self.locals
        pending = [value]
        while pending:
            node = pending.pop()
            if isinstance(node, A.AssignmentNode) or (
                isinstance(node, A.UnaryOpNode) and node.op in {"++", "--"}
            ):
                return True
            if isinstance(node, A.FunctionCallNode):
                written = self.written_parameters.get(str(call_name(node) or ""))
                if written is not None and (not local or any(map(any, written))):
                    return True
            pending.extend(
                get_child(node, field, key) for field, key in child_slot_list(node)
            )
        return False

    def fresh_name(self, use):
        while True:
            name = f"cgl_bit_field_{use}_{self.temporaries}"
            self.temporaries += 1
            if not self.scope.is_declared(name):
                return name

    def store(self, access, field, value, value_type, prelude):
        """The assignment that writes ``value`` to the bit-field and keeps the other bits of its unit."""
        unit = field.unit
        constant, placed = _placed(value, field, value_type)
        nodes = [placed] if placed is not None else []
        if field.width < unit.bits:
            word = _word(clone(access), field)
            if unit.bits < unit.word_bits:
                word = _call("uint", word)
            mask = ((1 << unit.bits) - 1) & ~(((1 << field.width) - 1) << field.offset)
            nodes.insert(0, _binary(word, "&", _unsigned(mask, unit.word_bits)))
        assignment = A.AssignmentNode(
            _word(access, field), _joined(unit, constant, nodes), "="
        )
        if not prelude:
            return assignment
        return A.BlockNode([*prelude, A.ExpressionStatementNode(assignment)])

    # Calls and initial values -----------------------------------------------------------------------------------
    def call(self, node):
        name = str(call_name(node) or "").split("<", 1)[0]
        if isinstance(node.function, _MEMBER_ACCESSES):
            name = node.function.member
        arguments = node.arguments or []
        if name in self.planner.structs:
            self._walk(node)
            return self.struct_call(node, name)
        types = self.parameter_types.get(name, [])
        types = types[0] if len(types) == 1 else []
        for index, argument in enumerate(arguments):
            if self.writes_argument(name, index, len(arguments)):
                lowered = self.place(argument)
            else:
                lowered = self.lowered(argument)
                declared = types[index] if index < len(types) else None
                lowered = self.initializer(lowered, declared)
            if lowered is not argument:
                set_child(node, "arguments", index, lowered)
        if isinstance(node.function, A.ASTNode) and not isinstance(
            node.function, A.IdentifierNode
        ):
            self._walk(node.function)
        return node

    def writes_argument(self, name, index, count):
        """Whether a call of ``name`` with ``count`` arguments writes the one at ``index``."""
        overloads = self.written_parameters.get(name)
        if overloads is not None:
            return any(index < len(written) and written[index] for written in overloads)
        if name.startswith("Interlocked"):
            has_original = count >= (4 if name.startswith("InterlockedCompare") else 3)
            return index == 0 or (has_original and index == count - 1)
        return name in _WRITING_BUILTINS or (
            index == 0 and name.startswith(_ATOMIC_PREFIXES)
        )

    def constructor(self, node):
        name = self.struct_name(node.constructor_type)
        if name not in self.holding:
            return node
        if not node.named_arguments:
            return self.struct_call(node, name)
        layout = self.layouts.get(name)
        packed = {}
        values = {}
        for member, value in node.named_arguments.items():
            field = layout.fields.get(member) if layout is not None else None
            if field is None:
                declared = self.scope.structs.get(name, {}).get(member)
                packed[member] = self.initializer(value, declared)
            else:
                values.setdefault(field.unit, {})[field] = value
        for unit, fields in values.items():
            packed[unit.name] = self.unit_value(unit, fields)
        node.named_arguments = packed
        return node

    def struct_call(self, node, name):
        """Pack the arguments of a structure constructor, whose nested values are already rewritten."""
        arguments = node.arguments or []
        if name not in self.holding or not arguments:
            return node
        declared = self.declared_members(name)
        if len(arguments) == 1 and len(declared) != 1:
            if (
                _is_zero(arguments[0])
                or self.struct_name(self.type_of(arguments[0])) == name
            ):
                return node
            self.refuse(
                f"structure {name!r}, which holds bit-fields, is constructed from one value",
                node,
            )
        if len(arguments) != len(declared):
            self.refuse(
                f"the constructor of structure {name!r}, which holds bit-fields, has {len(arguments)} arguments for "
                f"{len(declared)} members",
                node,
            )
        arguments[:] = self.packed_values(name, arguments)
        return node

    def declared_members(self, name):
        layout = self.layouts.get(name)
        if layout is not None:
            return layout.declared
        return [
            member
            for member in self.planner.structs[name].members
            if isinstance(member, A.StructMemberNode)
        ]

    def initializer(self, node, declared):
        """``node``, the value of something declared as ``declared``, with brace lists in the packed form."""
        declared = self.planner.aliases.resolve_type(declared)
        if isinstance(node, A.TernaryOpNode):
            for field in ("true_expr", "false_expr"):
                value = self.initializer(getattr(node, field), declared)
                set_child(node, field, None, value)
            return node
        if isinstance(declared, A.ArrayType):
            if isinstance(node, A.ArrayLiteralNode):
                node.elements[:] = [
                    self.element(element, declared.element_type)
                    for element in node.elements
                ]
            return node
        name = self.struct_name(declared)
        if name in self.holding and isinstance(node, A.ArrayLiteralNode):
            if len(node.elements) > len(self.declared_members(name)):
                self.refuse(
                    f"a brace list gives structure {name!r}, which holds bit-fields, more values than it has members",
                    node,
                )
            node.elements[:] = self.packed_values(name, node.elements)
        return node

    def element(self, node, declared):
        """A value inside a brace list or constructor: a nested aggregate needs braces, or a value of its type."""
        name = self.struct_name(declared, True)
        if (
            name in self.holding
            and not isinstance(node, (A.ArrayLiteralNode, A.ConstructorNode))
            and self.struct_name(self.type_of(node), True) != name
        ):
            self.refuse(
                f"a brace list spells the members of structure {name!r}, which holds bit-fields, without their own "
                "braces",
                node,
            )
        return self.initializer(node, declared)

    def packed_values(self, name, values):
        """The values of the packed members, from ``values`` for the declared ones in order (the rest are zero)."""
        layout = self.layouts.get(name)
        given = {
            member.name: value
            for member, value in zip(self.declared_members(name), values)
        }
        slots = layout.slots if layout is not None else self.declared_members(name)
        packed = []
        for slot in slots:
            if isinstance(slot, _Unit):
                fields = {
                    field: given[field.name]
                    for field in slot.fields
                    if field.name in given
                }
                if not fields and slot.fields and len(given) <= len(packed):
                    break
                packed.append(self.unit_value(slot, fields))
            elif slot.name in given:
                packed.append(self.element(given[slot.name], slot.member_type))
            else:
                break
        return packed

    def unit_value(self, unit, fields):
        constant, nodes = 0, []
        for field, value in fields.items():
            bits, placed = _placed(value, field, self.scope.infer(value))
            constant |= bits
            if placed is not None:
                nodes.append(placed)
        return _joined(unit, constant, nodes)
