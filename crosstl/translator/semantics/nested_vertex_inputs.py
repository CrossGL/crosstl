"""Vertex input structures that hold other structures, for targets whose vertex inputs are single values.

HLSL lets a vertex entry point take a structure with structure members, whose fields bind by their own semantics.
A GLSL vertex input cannot have a structure type (GLSL 4.60 section 4.3.4). :func:`flatten_nested_vertex_inputs`
gives such an entry point a parameter of a flat structure with one member per field, and starts its body by building
the source's structure from it.

In an array of structures each element takes the semantic indices after the ones of the element before it, as DXC
assigns them. A structure member with a semantic or location of its own, and an array of structures whose fields
carry explicit locations or built-ins, are left as they are.
"""

from __future__ import annotations

import copy
import re

from .. import ast as A
from .stage_varyings import (
    GLSL_TARGETS,
    INTERPOLATION,
    FreshNames,
    explicit_location,
    int_literal,
    literal_int,
    location_span,
    semantic,
    stage_name,
    stages,
    type_name,
)

__all__ = ["flatten_nested_vertex_inputs"]

_TARGETS = GLSL_TARGETS | {"webgl"}
_INDEXED = re.compile(r"(.*?)(\d*)")


def flatten_nested_vertex_inputs(program, target):
    """Give vertex entry points of ``program`` flat input structures when ``target`` needs them."""
    if str(target or "").lower() not in _TARGETS:
        return
    fresh = None
    for stage in stages(program):
        function = getattr(stage, "entry_point", None)
        if stage_name(stage) != "vertex" or function is None:
            continue
        structs = {
            struct.name: struct
            for struct in [
                *(getattr(program, "structs", None) or []),
                *(getattr(stage, "local_structs", None) or []),
            ]
            if isinstance(struct, A.StructNode)
        }
        prologue = []
        for parameter in function.parameters or []:
            struct = structs.get(type_name(parameter.param_type))
            if struct is None or not any(
                _element(member.member_type)[0] in structs for member in struct.members
            ):
                continue
            fields = _fields(struct, structs, (), 0, frozenset())
            if fields is None:
                continue
            fresh = fresh or FreshNames(program)
            prologue += _flatten(program, parameter, struct, fields, fresh)
        if prologue:
            function.body.statements[:0] = prologue


def _flatten(program, parameter, struct, fields, fresh):
    """Point ``parameter`` at a new flat structure; returns the statements that rebuild the source's value."""
    source, source_type = parameter.name, parameter.param_type
    parameter.name = fresh(f"{source}_fields")
    names, members, statements = set(), [], []
    statements.append(A.VariableNode(source, source_type))
    for path, member, attributes in fields:
        preferred = "_".join(str(step) for step in path)
        name, index = preferred, 1
        while name in names:
            index += 1
            name = f"{preferred}_{index}"
        names.add(name)
        members.append(
            A.StructMemberNode(
                name, copy.deepcopy(member.member_type), attributes=attributes
            )
        )
        target = A.IdentifierNode(source)
        for step in path:
            target = (
                A.ArrayAccessNode(target, int_literal(step))
                if isinstance(step, int)
                else A.MemberAccessNode(target, step)
            )
        value = A.MemberAccessNode(A.IdentifierNode(parameter.name), name)
        statements.append(A.ExpressionStatementNode(A.AssignmentNode(target, value)))
    flat = A.StructNode(fresh(f"{struct.name}_fields"), members)
    program.structs.append(flat)
    parameter.param_type = A.NamedType(flat.name)
    return statements


def _element(member_type):
    """The element type name of a possibly arrayed type, and its extents."""
    extents = []
    while isinstance(member_type, A.ArrayType):
        extents.append(literal_int(member_type.size))
        member_type = member_type.element_type
    return type_name(member_type), extents


def _fields(struct, structs, path, element, seen):
    """``(path, member, attributes)`` of every field below ``struct``, or ``None`` when one cannot be placed."""
    if struct.name in seen:
        return None
    seen = seen | {struct.name}
    found = []
    for member in struct.members:
        name, extents = _element(member.member_type)
        inner = structs.get(name)
        if inner is None:
            attributes = _element_attributes(member, element)
            if attributes is None:
                return None
            found.append(((*path, member.name), member, attributes))
            continue
        if semantic(member) is not None or explicit_location(member) is not None:
            return None
        if len(extents) > 1 or None in extents or (extents and element):
            return None
        for index in range(extents[0] if extents else 1):
            steps = (*path, member.name, *([index] if extents else []))
            fields = _fields(inner, structs, steps, element or index, seen)
            if fields is None:
                return None
            found += fields
    return found


def _element_attributes(member, element):
    """Copies of ``member``'s attributes for array element ``element``, whose semantic index is moved up."""
    attributes = copy.deepcopy(list(member.attributes or []))
    if not element:
        return attributes
    name = semantic(member)
    if name is None or name.startswith("gl_") or explicit_location(member) is not None:
        return None
    base, index = _INDEXED.fullmatch(name).groups()
    moved = int(index or 0) + element * location_span(member.member_type)
    for attribute in attributes:
        if attribute.name == name and name.lower() not in INTERPOLATION:
            attribute.name = f"{base}{moved}"
    return attributes
