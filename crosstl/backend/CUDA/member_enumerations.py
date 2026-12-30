"""Unscoped enumerations that a structure of a CUDA or HIP program declares.

The enumerators are constants of the structure, so they become its static members, which
:mod:`.static_members` declares at program scope. The name of the enumeration names its underlying type.

:func:`settle_enumerations` gives them their values and one type that holds them all ([dcl.enum]). It runs twice:
the first time for the declarations that name the enumeration, and again after the templates have their arguments.
"""

from __future__ import annotations

from ..common_ast import (
    BinaryOpNode,
    EnumNode,
    FunctionNode,
    StructNode,
    TypeAliasNode,
    VariableNode,
)
from .arithmetic_types import promoted_type
from .function_templates import template_parameters
from .integer_expressions import (
    UnknownValue,
    convert,
    evaluate,
    fits,
    integer_literal,
    integer_type,
    is_integral,
)
from .keyword_renames import source_identifier_names
from .record_types import base_names, parameter_name

__all__ = [
    "enumeration_members",
    "lower_member_enumerations",
    "settle_enumerations",
]

_PROGRAM_LISTS = ("statements", "functions", "structs", "typedefs", "global_variables")


def enumeration_members(enum):
    """What the unscoped ``enum`` declares in its structure: the static members, and the alias for its name."""
    if getattr(enum, "is_scoped", False):
        return [], None
    constants = _constants(enum)
    if not enum.name:
        return constants, None
    alias = TypeAliasNode(getattr(enum, "underlying_type", None) or "int", enum.name)
    alias.enumerator = constants[0].name if constants else None
    return constants, alias


def _constants(enum):
    constants, previous = [], None
    fixed = getattr(enum, "underlying_type", None)
    for member in enum.members or []:
        if isinstance(member, tuple):
            name, value = member
        else:
            name, value = member.name, getattr(member, "value", None)
        implicit = value is None
        if implicit:
            value = "0" if previous is None else BinaryOpNode(previous, "+", "1")
        constant = VariableNode(
            fixed or "int", name, value, qualifiers=["static", "constexpr"]
        )
        # Whether it is the first one, has no initial value, has a fixed type, and belongs to a named enumeration.
        constant.enumerator = (previous is None, implicit, bool(fixed), bool(enum.name))
        constants.append(constant)
        previous = name
    return constants


def lower_member_enumerations(program) -> None:
    """Declare the enumerations in the structures of a HIP ``program`` as the CUDA parser does."""
    for struct in _structures(program):
        members, types = [], {}
        for member in struct.members or []:
            if isinstance(member, VariableNode) and str(member.vtype) in types:
                # ``enum E { A } e;`` gives the declarator this type.
                member.vtype = types[str(member.vtype)]
            if not isinstance(member, EnumNode):
                members.append(member)
                continue
            underlying = getattr(member, "underlying_type", None) or "int"
            constants, alias = enumeration_members(member)
            if getattr(member, "is_scoped", False):
                members.append(member)
            members.extend(constants)
            if alias is not None:
                members.append(alias)
                underlying = member.name
            types[f"enum {member.name or '<anonymous>'}"] = underlying
        struct.members = members


def settle_enumerations(program, refuse=None) -> None:
    """Give the enumerators in the structures of ``program`` their values, and each enumeration its type.

    With ``refuse``, a function that takes a message, an enumeration that the program uses must have both.
    """
    if any(_groups(struct) for struct in _structures(program)):
        _Enumerations(program, refuse).run()


def _structures(program):
    items = getattr(program, "structs", None) or getattr(program, "statements", None)
    return [item for item in items or [] if isinstance(item, StructNode)]


def _groups(struct):
    """The enumerators in ``struct`` of each enumeration."""
    groups = []
    for member in struct.members or []:
        if isinstance(member, VariableNode) and hasattr(member, "enumerator"):
            if member.enumerator[0] or not groups:
                groups.append([])
            groups[-1].append(member)
    return groups


class _Enumerations:
    def __init__(self, program, refuse):
        self.program, self.refuse = program, refuse
        self.structs = _structures(program)
        self.functions, self.declared, self.members = {}, {}, {}
        self.values, self.pending = {}, set()
        # The enumerators of an enumeration, by the ``id`` of each of them.
        self.groups = {}
        for field in _PROGRAM_LISTS:
            for item in getattr(program, field, None) or []:
                self.declare(item)
        for struct in self.structs:
            own = self.members.setdefault(str(struct.name), {})
            for base in base_names(struct):
                own.update(self.members.get(base, {}))
            for member in struct.members or []:
                if isinstance(member, VariableNode):
                    own[str(member.name)] = (struct, member)
            for group in _groups(struct):
                self.groups.update((id(item), group) for item in group)

    def declare(self, item):
        if isinstance(item, FunctionNode):
            if "constexpr" in (getattr(item, "qualifiers", None) or ()):
                name = str(item.name).rsplit("::", 1)[-1]
                self.functions[name] = None if name in self.functions else item
        elif isinstance(item, EnumNode):
            group = _constants(item)
            for constant in group:
                self.groups[id(constant)] = group
                if not getattr(item, "is_scoped", False):
                    self.declared[str(constant.name)] = (None, constant)
                self.declared[f"{item.name}::{constant.name}"] = (None, constant)
        elif isinstance(item, VariableNode):
            self.declared[str(item.name)] = (None, item)

    def run(self):
        settled = [
            (struct, group, self.type_of_group(struct, group))
            for struct in self.structs
            if self.refuse is None or not template_parameters(struct)
            for group in _groups(struct)
        ]
        for struct, group, kind in settled:
            if kind is not None:
                self.settle(struct, group, kind)
            elif self.refuse is not None:
                self.drop(struct, group)

    def settle(self, struct, group, kind):
        """Write the values and the type of the enumerators ``group``."""
        first = group[0]
        _, _, fixed, named = first.enumerator
        aliases = [
            item
            for field in ("member_types", "members")
            for item in getattr(struct, field, None) or []
            if getattr(item, "enumerator", None) == first.name
        ]
        for alias in aliases:
            alias.alias_type = kind
        if self.refuse is not None and named and not fixed and kind != first.vtype:
            # The declarations with this type already have the one that was known before.
            self.refuse(
                f"The enumeration with '{struct.name}::{first.name}' has the type '{kind}' only for some template "
                "arguments"
            )
        for item in group:
            number, _ = self.value_of(struct, item)
            item.vtype, item.value = kind, integer_literal(number, kind)

    def drop(self, struct, group):
        """Refuse the enumerators ``group``, which have no known value, or drop them when nothing reads them."""
        unknown = next(item for item in group if self.value_of(struct, item) is None)
        struct.members = [
            item
            for item in struct.members
            if all(item is not constant for constant in group)
        ]
        used = source_identifier_names(self.program)
        if any(str(item.name) in used for item in group):
            self.refuse(
                f"The value of the enumerator '{struct.name}::{unknown.name}' cannot be told"
            )

    def type_of_group(self, struct, group):
        found = [self.value_of(struct, item) for item in group]
        if None in found:
            return None
        if group[0].enumerator[2]:
            return group[0].vtype
        return integer_type(*(number for number, _ in found))

    def value_of(self, struct, item):
        """``(value, type)`` of a constant of ``struct`` or of the program, or ``None``."""
        key = id(item)
        if key not in self.values:
            if key in self.pending:
                return None
            self.pending.add(key)
            try:
                self.values[key] = self.read(struct, item)
            except UnknownValue:
                self.values[key] = None
            self.pending.discard(key)
        return self.values[key]

    def read(self, struct, item):
        group = self.groups.get(id(item))
        if group is not None and item.enumerator[1]:
            found = self.next_value(struct, group, item)
        elif item.value is None:
            raise UnknownValue
        else:
            found = evaluate(
                item.value,
                lambda name: self.lookup(name, struct, group),
                self.functions,
            )
        words = {*str(item.vtype).split(), *(item.qualifiers or ())}
        if group is None and not words & {"const", "constexpr"}:
            raise UnknownValue
        if (group is not None and not item.enumerator[2]) or "auto" in words:
            return found
        if not is_integral(item.vtype) or (
            group is not None and not fits(found[0], item.vtype)
        ):
            raise UnknownValue
        return convert(found[0], item.vtype), str(item.vtype)

    def next_value(self, struct, group, item):
        """The value of an enumerator without an initial one ([dcl.enum]p2, p5)."""
        at = next(index for index, other in enumerate(group) if other is item)
        if at == 0:
            return 0, "int"
        found = self.value_of(struct, group[at - 1])
        if found is None:
            raise UnknownValue
        number, vtype = found[0] + 1, found[1]
        if not fits(number, vtype):
            vtype = integer_type(number)
        if vtype is None:
            raise UnknownValue
        return number, vtype

    def lookup(self, name, struct, group):
        """The constant that ``name`` names in an initial value in ``struct``, seen from the enumeration ``group``."""
        parameters = template_parameters(struct) if struct is not None else None
        if any(parameter_name(item) == name for item in parameters or ()):
            return None
        found = self.declaration(name.removeprefix("::"), struct)
        if found is None:
            return None
        owner, item = found
        value = self.value_of(owner, item)
        other = self.groups.get(id(item))
        if value is None or other is None or other is group:
            return value
        # After its closing brace, an enumerator has the type of its enumeration.
        kind = self.type_of_group(owner, other)
        return None if kind is None else (value[0], promoted_type(kind))

    def declaration(self, name, struct):
        scope = str(struct.name) if struct is not None else ""
        owner, _, member = name.rpartition("::")
        if not owner and scope and name in self.members[scope]:
            return self.members[scope][name]
        while True:
            outer = f"{scope}::" if scope else ""
            if owner and member in self.members.get(outer + owner, {}):
                return self.members[outer + owner][member]
            if outer + name in self.declared:
                return self.declared[outer + name]
            if not scope:
                return None
            scope = scope.rpartition("::")[0]
