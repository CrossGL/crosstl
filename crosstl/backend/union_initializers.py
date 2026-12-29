"""Brace lists that initialize a union in a function: ``word x = {.f = v}``, ``{v}`` and ``(word){.f = v}``.

A brace list initializes one member of a union, the designated one or else the first (C11 6.7.9p17, C++20
[dcl.init.aggr]). CrossGL writes a union as a structure whose members share storage, and has no constructor that
fills one member only. :func:`construct_unions` runs before the program is imported and replaces each such list by a
call of a function that declares a union, stores the member and returns it. Lists inside array and structure lists are
found as well, where the element or member they initialize is written with its own braces.

A declaration in a function whose list has other designators becomes ``T x = (T){...}``, since the importers place the
values of a compound literal by its designators (:mod:`.compound_literals`).

A constant with unions outside a function cannot call one, so each function that names it gets a constant of its own,
and the program's goes. Its list used to lose the designator, so ``{.u = 5}`` stored 5 as the first member's type.

A list stays as it is, and the importer refuses it, when it initializes a member that is an array or a structure, or
has several designators or elements. So does the list of a variable outside a function that the host can set.
"""

from __future__ import annotations

import copy
import re
from functools import cached_property

from .common_ast import (
    AssignmentNode,
    CastNode,
    DesignatedInitializerNode,
    FunctionCallNode,
    FunctionNode,
    InitializerListNode,
    MemberAccessNode,
    ReturnNode,
    StructNode,
    TypeAliasNode,
    VariableNode,
)

__all__ = ["construct_unions", "construct_unions_of_statements"]

_ARRAY = re.compile(r"(?P<element>.*?)\s*\[(?P<extent>[^\[\]]*)\](?P<rest>.*)")
_QUALIFIERS = re.compile(
    r"\b(?:const|volatile|static|struct|union|constexpr|__\w+__|__(?:private|local|global|constant)|private)\b"
)
_NAME = re.compile(r"[A-Za-z_]\w*")


def _plain(type_name):
    return " ".join(_QUALIFIERS.sub(" ", str(type_name or "")).split())


def _has_designators(value):
    return isinstance(value, InitializerListNode) and any(
        isinstance(item, DesignatedInitializerNode) or _has_designators(item)
        for item in value.elements or []
    )


class _Constructor:
    def __init__(self, declarations, taken, parameter):
        self.parameter = parameter
        self.records = {
            node.name: node
            for node in declarations
            if isinstance(node, StructNode) and node.name
        }
        self.aliases = {
            node.name: node.alias_type
            for node in declarations
            if isinstance(node, TypeAliasNode)
        }
        self._taken = taken
        self.helpers = {}
        self.calls = 0

    @cached_property
    def taken(self):
        """Only a synthesized helper needs a collision-free name."""
        return set(self._taken() if callable(self._taken) else self._taken)

    def record(self, type_name):
        name = _plain(type_name)
        for _ in range(8):
            if name in self.records or name not in self.aliases:
                break
            name = _plain(self.aliases[name])
        return self.records.get(name)

    def converted(self, type_name, value):
        """``value``, which initializes an object of type ``type_name``, with the lists of unions replaced."""
        if isinstance(value, DesignatedInitializerNode):
            return value
        if not isinstance(value, InitializerListNode):
            return value
        array = _ARRAY.fullmatch(_plain(type_name))
        elements = value.elements or []
        if array is not None:
            element = array["element"] + array["rest"]
            for index, item in enumerate(elements):
                if isinstance(item, DesignatedInitializerNode):
                    if len(item.designators or ()) == 1:
                        item.value = self.converted(element, item.value)
                else:
                    elements[index] = self.converted(element, item)
            return value
        record = self.record(type_name)
        if record is None:
            return value
        members = [
            member
            for member in record.members or []
            if isinstance(member, VariableNode)
            and "static" not in (member.qualifiers or ())
        ]
        if getattr(record, "is_union", False):
            return self.constructed(record, members, elements) or value
        self.structure(members, elements)
        return value

    def structure(self, members, elements):
        names = [member.name for member in members]
        position = 0
        for index, item in enumerate(elements):
            held = item
            if isinstance(item, DesignatedInitializerNode):
                designators = item.designators or ()
                if len(designators) != 1 or designators[0][1] not in names:
                    return
                position, held = names.index(designators[0][1]), item.value
            if position >= len(members):
                return
            member = members[position]
            if not isinstance(held, InitializerListNode) and (
                "[" in str(member.vtype) or self.record(member.vtype)
            ):
                return  # A value without braces may be the first of several that fill the member.
            made = self.converted(member.vtype, held)
            if held is item:
                elements[index] = made
            else:
                item.value = made
            position += 1

    def constructed(self, record, members, elements):
        if len(elements) != 1 or not members:
            return None
        member, value = members[0], elements[0]
        if isinstance(value, DesignatedInitializerNode):
            designators = value.designators or ()
            named = [item for item in members if item.name == designators[0][1]]
            if len(designators) != 1 or designators[0][0] != "field" or not named:
                return None
            member, value = named[0], value.value
        value = self.converted(member.vtype, value)
        if isinstance(value, InitializerListNode):
            if len(value.elements or ()) != 1:
                return None
            value = value.elements[0]
        if (
            "[" in str(member.vtype)
            or "*" in str(member.vtype)
            or isinstance(value, (InitializerListNode, DesignatedInitializerNode))
            or (self.record(member.vtype) and not isinstance(value, FunctionCallNode))
        ):
            return None
        call = FunctionCallNode(self.helper(record, member), [value])
        call.constructed_union = record
        self.calls += 1
        return call

    def helper(self, record, member):
        key = record.name, member.name
        if key not in self.helpers:
            name = f"cgl_{record.name}_from_{member.name}"
            while name in self.taken:
                name += "_"
            self.taken.add(name)
            body = [
                VariableNode(record.name, "made"),
                AssignmentNode(MemberAccessNode("made", member.name), "value"),
                ReturnNode("made"),
            ]
            parameter = self.parameter(_plain(member.vtype), "value")
            self.helpers[key] = FunctionNode(record.name, name, [parameter], body)
        return self.helpers[key].name


def _strings(value):
    pending = [value]
    while pending:
        value = pending.pop()
        if isinstance(value, str):
            yield value
        elif isinstance(value, dict):
            pending.extend(value.values())
        elif isinstance(value, (list, tuple)):
            pending.extend(value)
        elif hasattr(value, "__dict__"):
            pending.extend(vars(value).values())


def _is_constant(variable, qualifiers):
    words = {*str(variable.vtype).split(), *map(str, variable.qualifiers or ())}
    return not words.isdisjoint(qualifiers)


def _move_constants(constructor, variables, functions, qualifiers):
    """Copy the constants of ``variables`` with union lists into the functions that name them.

    Returns the constants that went, which the program no longer declares.
    """
    if not any(
        getattr(record, "is_union", False) for record in constructor.records.values()
    ):
        return []
    moved, gone = [], []
    # The copies of a value share the records that its calls name.
    shared = {id(record): record for record in constructor.records.values()}
    for variable in variables:
        if not isinstance(variable.value, InitializerListNode) or not _is_constant(
            variable, qualifiers
        ):
            continue
        count = constructor.calls
        value = constructor.converted(variable.vtype, copy.deepcopy(variable.value))
        if constructor.calls != count:
            moved.append(VariableNode(_plain(variable.vtype), variable.name, value))
            gone.append(variable)
    if not moved:
        return []
    for function in functions:
        if not getattr(function, "body", None):
            continue
        words = {
            word for text in _strings(function.body) for word in _NAME.findall(text)
        }
        used = set()
        # A constant may name an earlier one.
        for constant in reversed(moved):
            if constant.name in words:
                used.add(constant.name)
                for text in _strings(constant.value):
                    words.update(_NAME.findall(text))
        function.body[0:0] = [
            copy.deepcopy(constant, dict(shared))
            for constant in moved
            if constant.name in used
        ]
    return gone


def construct_unions(
    declarations,
    functions,
    taken,
    parameter=VariableNode,
    variables=(),
    constant_qualifiers=("const", "constexpr"),
):
    """Rewrite the brace lists of unions in ``functions`` in place; returns the functions the program now needs.

    ``declarations`` are the program's records and type aliases. ``taken`` gives the names it uses, either directly
    or as a callable returning them. ``parameter`` makes the importer's function parameter from its type and name.
    ``variables`` holds the program's variables. Those with one of ``constant_qualifiers`` are constants, and leave
    the list where functions get copies.
    """
    constructor = _Constructor(declarations, taken, parameter)
    globals_ = [node for node in variables if isinstance(node, VariableNode)]
    moved = {
        id(node)
        for node in _move_constants(
            constructor, globals_, functions, constant_qualifiers
        )
    }
    if moved:
        variables[:] = [node for node in variables if id(node) not in moved]

    def rewrite(value):
        if isinstance(value, list):
            value[:] = [rewrite(item) for item in value]
        elif isinstance(value, tuple):
            return tuple(rewrite(item) for item in value)
        elif hasattr(value, "__dict__"):
            for field, held in list(vars(value).items()):
                if isinstance(held, (list, tuple)) or hasattr(held, "__dict__"):
                    setattr(value, field, rewrite(held))
            if isinstance(value, VariableNode):
                made = constructor.converted(value.vtype, value.value)
                if _has_designators(made):
                    # The importers place the values of a compound literal by their designators.
                    made = CastNode(_plain(value.vtype), made)
                value.value = made
            elif isinstance(value, CastNode):
                made = constructor.converted(value.target_type, value.expression)
                if isinstance(made, FunctionCallNode) and made is not value.expression:
                    return made
        return value

    for function in functions:
        if getattr(function, "body", None):
            function.body = rewrite(function.body)
    return list(constructor.helpers.values())


def construct_unions_of_statements(program, taken, constant_qualifiers):
    """:func:`construct_unions` for a program that keeps its declarations in ``statements``, in order."""
    statements = program.statements
    helpers = construct_unions(
        statements,
        [node for node in statements if isinstance(node, FunctionNode)],
        taken,
        lambda type_name, name: {"type": type_name, "name": name},
        statements,
        constant_qualifiers,
    )
    for helper in helpers:
        last = max(
            index
            for index, node in enumerate(statements)
            if isinstance(node, StructNode) and node.name == helper.return_type
        )
        statements.insert(last + 1, helper)
