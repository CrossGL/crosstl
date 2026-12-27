"""Constructors for the structures whose members have default initializers.

``struct Light { float intensity = 1.0; float3 color; };`` has no constructor, yet every ``Light`` that is declared,
or initialized with fewer values than it has members, starts with an intensity of 1.0. So does a structure that holds
a ``Light``, or a member whose type has a default constructor. CrossGL structures have no member initializers. Such an
aggregate therefore gets the constructor that initializes its members in order::

    Light(float intensity = 1.0, float3 color = float3()) : intensity(intensity), color(color) {}

which writes every omitted value: ``Light light;`` becomes ``Light light = Light(1.0, vec3(0.0));``.

The parameters stop at the first member that a parameter cannot carry, such as an array. Such a structure is
constructed like one that declares a constructor (:mod:`.crossgl_codegen.constructors`), whose generated function
applies the initializers of the other members.
"""

from __future__ import annotations

import re

from .MetalAst import (
    ConstructorInitializerNode,
    ConstructorNode,
    DesignatedInitializerNode,
    VariableNode,
    VectorConstructorNode,
)

__all__ = [
    "aggregate_constructor",
    "aggregate_constructor_arguments",
    "declare_aggregate_constructors",
    "has_every_member",
]


_VALUE_TYPE = re.compile(
    r"(?:bool|u?char|u?short|u?int|u?long|half|float|bfloat|size_t|u?int(?:8|16|32|64)_t)"
    r"(?P<shape>[234](?:x[234])?)?"
)


def _is_static(member):
    return "static" in {
        str(item).lower() for item in getattr(member, "qualifiers", None) or []
    }


def _data_members(struct_node):
    return [
        member
        for member in getattr(struct_node, "members", None) or []
        if isinstance(member, VariableNode) and not _is_static(member)
    ]


def declare_aggregate_constructors(converter, structs):
    """Give every aggregate of ``structs`` whose construction is not trivial its constructor."""
    by_name = {}
    for struct_node in structs:
        for name in (struct_node.name, getattr(struct_node, "qualified_name", None)):
            if name:
                by_name[converter.normalized_metal_type(str(name))] = struct_node

    def struct_of(member):
        resolved = converter.normalized_metal_type(
            converter.resolve_type_alias(str(member.vtype))
        )
        return by_name.get(resolved)

    def constructed(member):
        if "*" in str(member.vtype):
            # A pointer to a structure constructs nothing.
            return False
        owner = struct_of(member)
        return owner is not None and bool(getattr(owner, "constructors", None))

    pending = [
        struct_node
        for struct_node in structs
        if not getattr(struct_node, "constructors", None)
        and not getattr(struct_node, "template_parameters", None)
        and not getattr(struct_node, "generics", None)
        and not getattr(struct_node, "aggregate_kind", None) == "union"
        and not getattr(struct_node, "base_types", None)
    ]
    changed = True
    while changed:
        changed = False
        for struct_node in list(pending):
            members = _data_members(struct_node)
            if any(
                getattr(member, "default_value", None) is not None
                or constructed(member)
                for member in members
            ):
                struct_node.constructors = [
                    _constructor(converter, struct_node, members, struct_of)
                ]
                pending.remove(struct_node)
                changed = True


def _constructor(converter, struct_node, members, struct_of):
    parameters = []
    initializers = []
    for member in members:
        declared = converter.normalized_metal_type(
            converter.resolve_type_alias(str(member.vtype))
        )
        if getattr(member, "array_sizes", None) or not (
            _VALUE_TYPE.fullmatch(declared) or struct_of(member) is not None
        ):
            break
        parameter = VariableNode(
            member.vtype,
            member.name,
            # The address space of what a pointer member points to.
            qualifiers=list(getattr(member, "qualifiers", None) or []),
        )
        parameter.default_value = getattr(member, "default_value", None)
        if parameter.default_value is None:
            parameter.default_value = _zero(member.vtype, declared)
        parameters.append(parameter)
        initializers.append(
            ConstructorInitializerNode(member.name, [VariableNode("", member.name)])
        )
    constructor = ConstructorNode(
        struct_node.name,
        parameters,
        [],
        initializers=initializers,
        # A value does not convert to an aggregate.
        qualifiers=["explicit"],
        source_location=getattr(struct_node, "source_location", None),
    )
    constructor.owner_qualified_name = getattr(struct_node, "qualified_name", None)
    constructor.aggregate_member_names = [member.name for member in members]
    return constructor


def _zero(declared_type, resolved):
    """The value of a member that an initializer list leaves out and that has no initializer of its own."""
    match = _VALUE_TYPE.fullmatch(resolved)
    if match is None:
        return VectorConstructorNode(declared_type, [])
    zero = "0.0" if re.match(r"half|b?float", resolved) else "0"
    if match.group("shape") is None:
        return "false" if resolved == "bool" else zero
    columns, _x, rows = match.group("shape").partition("x")
    count = int(columns) * int(rows) if rows else 1
    return VectorConstructorNode(declared_type, [zero] * count)


def aggregate_constructor(constructors):
    """The constructor :func:`declare_aggregate_constructors` made, or None for declared ones."""
    if (
        len(constructors) == 1
        and getattr(constructors[0], "aggregate_member_names", None) is not None
    ):
        return constructors[0]
    return None


def has_every_member(constructor):
    """Whether the parameters of an aggregate's constructor are all its members."""
    return len(constructor.params) == len(constructor.aggregate_member_names)


def aggregate_constructor_arguments(constructor, elements):
    """The arguments of ``constructor`` for the values of an initializer list.

    None stands for a list that gives every member a value, which needs no constructor. The second result says why a list
    cannot be written as a call.
    """
    names = constructor.aggregate_member_names
    if any(isinstance(element, DesignatedInitializerNode) for element in elements):
        values = {}
        for element in elements:
            designators = getattr(element, "designators", None) or []
            name = (
                designators[0][1]
                if len(designators) == 1 and designators[0][0] == "field"
                else None
            )
            if name not in names:
                return None, ("a designated initializer does not name one member")
            values[name] = element.value
        parameters = [parameter.name for parameter in constructor.params]
        if not set(values) <= set(parameters):
            return None, (
                "a designated member follows one that a constructor parameter cannot carry"
            )
        last = max(parameters.index(name) for name in values)
        return [
            values.get(parameter.name, parameter.default_value)
            for parameter in constructor.params[: last + 1]
        ], None
    if len(elements) <= len(constructor.params):
        return list(elements), None
    if len(elements) == len(names):
        return None, None
    return None, (
        "the list leaves out members with default initializers after a member that a constructor parameter "
        "cannot carry"
    )
