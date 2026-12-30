"""Static data members of CUDA and HIP structures.

``static constexpr int N = 4;`` in a structure ``S`` declares one constant of the program and no part of an object.
CrossGL structures have no such member, so :func:`hoist_static_members` declares ``S_N`` at program scope and writes it
where the program reads ``S::N``, ``s.N``, or ``N`` in a declaration or member function of ``S`` or of a structure
derived from it. A member without a value here, or whose value depends on a template parameter, stays where it is.
"""

from __future__ import annotations

import re

from ..common_ast import (
    BinaryOpNode,
    EnumNode,
    ForNode,
    FunctionNode,
    MemberAccessNode,
    RangeForNode,
    StructNode,
    TypeAliasNode,
    VariableNode,
)
from .array_extents import IntegerConstants, fold_integer_constant
from .keyword_renames import source_identifier_names
from .record_types import base_names, parameter_name, parameter_type, type_words, walk

__all__ = [
    "enumerator_constants",
    "hoist_static_members",
    "hoist_static_members_of_statements",
    "is_static_member",
    "lower_member_enumerations",
]

_NAME = re.compile(r"(?<![\w.])[A-Za-z_]\w*")
# Words of an expression or a type that name nothing the program declares.
_WORDS = frozenset(
    "true false nullptr sizeof const constexpr static volatile auto void bool char short int long float double half "
    "signed unsigned struct".split()
)
_MAX_INT = 2**31 - 1
# Fields that declare or select a name rather than read one.
_DECLARING_FIELDS = frozenset({"name", "member"})


def is_static_member(member) -> bool:
    return isinstance(member, VariableNode) and "static" in (
        getattr(member, "qualifiers", None) or []
    )


def enumerator_constants(enum):
    """The enumerators of the unscoped ``enum`` that a structure declares, as its static members."""
    if getattr(enum, "is_scoped", False):
        return []
    values, previous = [], None
    for name, value in enum.members or []:
        if value is None:
            value = "0" if previous is None else BinaryOpNode(previous, "+", "1")
        values.append((name, value))
        previous = name
    kind = getattr(enum, "underlying_type", None) or _enumeration_type(values)
    return [
        VariableNode(kind, name, value, qualifiers=["static", "constexpr"])
        for name, value in values
    ]


def _enumeration_type(values):
    """The type that holds the ``(name, value)`` pairs of an enumeration ([dcl.enum]p7)."""
    known = IntegerConstants()
    for name, value in values:
        known.declare(name, fold_integer_constant(value, known))
    numbers = [known.lookup(name) for name, _value in values]
    unsigned = any(number and number[0] > _MAX_INT for number in numbers)
    return "unsigned int" if unsigned else "int"


def lower_member_enumerations(program, evaluate) -> None:
    """Declare the unscoped enumerations in the structures of a HIP ``program`` as the CUDA parser does.

    The enumerators become static members, and the name of the enumeration one of its underlying type.
    ``evaluate(value, known)`` gives the number that an initial value has, or ``None``.
    """
    for struct in program.statements:
        if not isinstance(struct, StructNode):
            continue
        members, types = [], {}
        for member in struct.members or []:
            if not isinstance(member, EnumNode) or getattr(member, "is_scoped", False):
                if isinstance(member, VariableNode) and str(member.vtype) in types:
                    # ``enum E { A } e;`` gives the declarator this type.
                    member.vtype = types[str(member.vtype)]
                members.append(member)
                continue
            constants = enumerator_constants(member)
            underlying = constants[0].vtype if constants else "int"
            types[f"enum {member.name or '<anonymous>'}"] = underlying
            known = {}
            for constant in constants:
                number = evaluate(constant.value, known)
                if number is not None:
                    known[constant.name] = number
                    constant.value = str(number)
                members.append(constant)
            if member.name:
                members.append(TypeAliasNode(underlying, member.name))
        struct.members = members


def hoist_static_members(program, builtin=()) -> None:
    """Declare the constant static members of the structures of a CUDA ``program`` at program scope.

    The structures named in ``builtin`` are read as CrossGL's own types and stay as they are.
    """
    variables = program.global_variables
    structs = [item for item in program.structs if str(item.name) not in builtin]
    for _, member in _hoist(
        program, structs, _declared_names([*variables, *program.structs])
    ):
        read = {name for text in _strings(member.value) for name in _NAME.findall(text)}
        after = [
            index for index, item in enumerate(variables) if str(item.name) in read
        ]
        variables.insert(after[-1] + 1 if after else 0, member)


def hoist_static_members_of_statements(program) -> None:
    """:func:`hoist_static_members` for a HIP program, which keeps its declarations in one list, in source order.

    An integer literal is written where the program reads the member: the HIP reader does so for bases and nested
    structures too, so the member stays for it.
    """
    statements = program.statements
    for struct, member in _hoist(
        program, statements, _declared_names(statements), literals=True
    ):
        index = next(at for at, item in enumerate(statements) if item is struct)
        statements.insert(index, member)


def _declared_names(declarations):
    """The names of the variables and enumerators that ``declarations`` give the program."""
    names = set()
    for item in declarations:
        if isinstance(item, VariableNode):
            names.add(str(item.name))
        elif type(item).__name__ == "EnumNode":
            for member in item.members or []:
                names.add(
                    str(
                        member[0]
                        if isinstance(member, tuple)
                        else getattr(member, "name", member)
                    )
                )
    return names


def _hoist(program, structs, declared, literals=False):
    """Take the constant static members out of ``structs`` and rewrite their uses; ``(struct, member)`` of each."""
    structs = [item for item in structs if getattr(item, "members", None)]
    if not any(is_static_member(item) for struct in structs for item in struct.members):
        return []
    taken = set(source_identifier_names(program))
    owned, hoisted = {}, []
    for struct in structs:
        owner = str(struct.name)
        names = owned.setdefault(owner, {})
        for base in base_names(struct):
            names.update(owned.get(base, {}))
        kept = []
        for member in struct.members:
            if not is_static_member(member) or not _is_constant(
                member, {*declared, *names}
            ):
                if isinstance(member, VariableNode):
                    # A field in a derived record hides a constant of its base.
                    names.pop(str(member.name), None)
                kept.append(member)
                continue
            if literals and _is_integer_literal(member):
                names[str(member.name)] = member.value
                kept.append(member)
                continue
            name = f"{re.sub(r'[^0-9A-Za-z]+', '_', owner)}_{member.name}"
            while name in taken:
                name += "_"
            taken.add(name)
            names[str(member.name)] = name
            hoisted.append((struct, member))
        struct.members = kept
    if not any(owned.values()):
        return []
    for struct, member in hoisted:
        names = owned[str(struct.name)]
        member.value = _Uses(names, {}, {}).of(member.value)
        member.vtype = _Uses(names, {}, {}).of(member.vtype)
        member.name = names[str(member.name)]
    fields = {
        str(member.name)
        for struct in structs
        for member in struct.members
        if isinstance(member, VariableNode) and not is_static_member(member)
    }
    qualified = {
        (owner, name): made
        for owner, names in owned.items()
        for name, made in names.items()
    }
    choices = {}
    for (_, name), made in qualified.items():
        choices.setdefault(name, set()).add(made)
    selected = {
        name: next(iter(values))
        for name, values in choices.items()
        if name not in fields and len(values) == 1
    }
    members = [member for _, member in hoisted]
    for struct in structs:
        names = owned[str(struct.name)]
        if names:
            _rewrite_in_structure(struct, names)
    everywhere = _Uses({}, qualified, selected, choices.keys() - selected.keys())
    everywhere.fields(program)
    for member in members:
        everywhere.fields(member)
    return hoisted


def _is_constant(member, declared):
    """Whether the program gives the value of ``member`` here, from names that are declared at program scope."""
    if getattr(member, "value", None) is None:
        return False
    texts = [str(member.vtype).split("[", 1)[1]] if "[" in str(member.vtype) else []
    texts += _strings(member.value)
    return all(
        name in declared or name in _WORDS
        for text in texts
        if not text.startswith(('"', "'"))
        for name in _NAME.findall(re.sub(r"\w+(?:<[^<>]*>)?::\w+", "", text))
    )


def _is_integer_literal(member):
    words = str(member.vtype).replace("const", " ").replace("constexpr", " ").split()
    return words == ["int"] and str(member.value).removeprefix("-").isdigit()


def _strings(value):
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return [text for item in value for text in _strings(item)]
    if hasattr(value, "__dict__"):
        return [
            text
            for field, item in vars(value).items()
            if field not in {"op", "operator", "source_location"}
            for text in _strings(item)
        ]
    return []


def _rewrite_in_structure(struct, names):
    """Write the constants for the bare names that the declarations and member functions of ``struct`` read."""
    functions = []
    for field in (
        "members",
        "methods",
        "static_methods",
        "constructors",
        "conversions",
        "friends",
    ):
        for item in getattr(struct, field, None) or []:
            if isinstance(item, FunctionNode):
                functions.append(item)
            else:
                _Uses(names, {}, {}).fields(item)
    for function in functions:
        local = {
            str(node.name) for node in walk(function) if isinstance(node, VariableNode)
        } | {parameter_name(item) for item in getattr(function, "params", None) or []}
        visible = {name: made for name, made in names.items() if name not in local}
        _Uses(visible, {}, {}).fields(function)


class _Uses:
    """Writes constants for ``bare`` names, ``qualified`` ones and members ``selected`` from an object."""

    def __init__(self, bare, qualified, selected, ambiguous=()):
        self.bare = bare
        self.qualified = qualified
        self.selected = selected
        self.ambiguous = ambiguous
        self.receivers = None
        self.seen = set()

    def fields(self, node):
        """Rewrite what the fields of ``node`` and of the nodes under it read."""
        if id(node) in self.seen:
            return
        self.seen.add(id(node))
        outer = self.receivers
        if self.ambiguous and isinstance(node, FunctionNode):
            self.receivers = {
                parameter_name(p): parameter_type(p) for p in node.params or []
            }
        elif outer is not None:
            if isinstance(node, ForNode):
                self.receivers = outer.copy()
            elif isinstance(node, VariableNode):
                self.receivers[str(node.name)] = node.vtype
        for field, value in vars(node).items():
            # Outside the record only a qualified name in text can change.
            if isinstance(value, str) and (
                field in _DECLARING_FIELDS or (not self.bare and "::" not in value)
            ):
                continue
            if value is None or type(value) in (bool, int, float):
                continue
            if field == "body" and outer is not None and isinstance(node, RangeForNode):
                self.receivers = {**outer, str(node.name): node.vtype}
            changed = self.of(value)
            if changed is not value and changed != value:
                setattr(node, field, changed)
        self.receivers = outer

    def of(self, value):
        """``value`` with its uses of the constants written by their new names."""
        if isinstance(value, str):
            return self.text(value) if self.bare or "::" in value else value
        if isinstance(value, list):
            outer = self.receivers
            if outer is not None and any(isinstance(v, VariableNode) for v in value):
                self.receivers = outer.copy()
            value[:] = [self.of(item) for item in value]
            self.receivers = outer
            return value
        if isinstance(value, tuple):
            changed = tuple(self.of(item) for item in value)
            return value if changed == value else changed
        if isinstance(value, dict):
            for key in value:
                if key != "name":
                    value[key] = self.of(value[key])
            return value
        if not hasattr(value, "__dict__"):
            return value
        if isinstance(value, MemberAccessNode):
            name = str(value.member)
            if name in self.selected:
                return self.selected[name]
            # Specializations can declare different constants with the same
            # spelling. Only replace a direct object read. A call or subscript
            # may carry side effects, and a field of another type must survive.
            if (
                name in self.ambiguous
                and self.receivers is not None
                and isinstance(value.object, str)
                and not value.is_pointer
            ):
                owner = type_words(self.receivers.get(value.object))
                if (owner, name) in self.qualified:
                    return self.qualified[owner, name]
        self.fields(value)
        return value

    def text(self, value):
        if value.startswith(('"', "'")):
            return value
        if "::" in value and self.qualified:
            value = re.sub(
                r"(?:\w+::)*?(\w+)::(\w+)\b(?!::)",
                lambda match: self.qualified.get((match[1], match[2]), match[0]),
                value,
            )
        if self.bare and not value.isspace():
            names = "|".join(map(re.escape, self.bare))
            value = re.sub(
                rf"(?<![\w.:])(?:{names})\b(?!\s*::)",
                lambda match: self.bare[match[0]],
                value,
            )
        return value
