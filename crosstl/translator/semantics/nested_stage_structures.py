"""Stage interface structures that hold other structures, for targets that link single values.

HLSL lets a vertex or fragment entry point take or return a structure with structure members, whose fields bind by
their own semantics. A GLSL vertex input cannot have a structure type (GLSL 4.60 section 4.3.4), a WGSL member of a
structure type takes no ``@location``, and a stage that nests a structure must still link by field with one that
does not. :func:`flatten_nested_stage_structures` gives such an entry point a parameter of a flat structure with one
member per field, and starts its body by building the source's structure from it. An entry point that returns such a
structure, or writes one to its only ``out`` parameter, returns a flat structure, filled at each ``return``.

One structure can also be both a vertex input and a varying. A target spells the two differently (Metal's
``[[attribute(n)]]`` and ``[[user(name)]]``), and a position is an attribute in one and a built-in in the other, so
the entry point takes a copy of the structure.

In an array of structures each element takes the semantic indices after the ones of the element before it, as DXC
assigns them. A structure member with a semantic or location of its own, and an array of structures whose fields
carry explicit locations or built-ins, are left as they are.
"""

from __future__ import annotations

import copy
import re

from .. import ast as A
from .returned_output_structures import return_output, returns
from .stage_varyings import (
    GLSL_TARGETS,
    INTERPOLATION,
    SPIRV_TARGETS,
    FreshNames,
    explicit_location,
    int_literal,
    literal_int,
    location_span,
    replace_statement,
    semantic,
    slots,
    stage_name,
    stages,
    type_name,
)

__all__ = ["flatten_nested_stage_structures"]

_GLSL_FAMILY = GLSL_TARGETS | {"webgl"}
_TARGETS = _GLSL_FAMILY | SPIRV_TARGETS | {"metal", "wgsl", "webgpu"}
# Slang nests interface structures as HLSL does, but spells a vertex attribute and a position differently.
_COPYING_TARGETS = _TARGETS | {"slang"}
_STAGES = frozenset({"vertex", "fragment"})
_INDEXED = re.compile(r"(.*?)(\d*)")


def flatten_nested_stage_structures(program, target):
    """Give the vertex and fragment entry points of ``program`` flat interfaces when ``target`` needs them."""
    target = str(target or "").lower()
    if target not in _COPYING_TARGETS:
        return
    fresh = None
    vertex_inputs = set()
    entries = [
        (stage_name(stage), stage, stage.entry_point)
        for stage in stages(program)
        if stage_name(stage) in _STAGES and getattr(stage, "entry_point", None)
    ]
    for kind, stage, function in sorted(
        entries, key=lambda entry: entry[0] != "vertex"
    ):
        structs = {
            struct.name: struct
            for struct in [
                *(getattr(program, "structs", None) or []),
                *(getattr(stage, "local_structs", None) or []),
            ]
            if isinstance(struct, A.StructNode)
        }

        prologue, passed = [], set()
        for parameter in list(function.parameters or []):
            shared = vertex_inputs
            if kind == "vertex":
                shared = {type_name(function.return_type)}
            fields = _interface_fields(parameter.param_type, structs, target, shared)
            if fields is None and kind == "vertex" and target in _GLSL_FAMILY:
                fields = _nested_fields(parameter.param_type, structs)
            if fields is None:
                if kind == "vertex":
                    passed.add(type_name(parameter.param_type))
                continue
            directions = {str(item).lower() for item in parameter.qualifiers or []}
            if "out" in directions and type_name(function.return_type) == "void":
                return_output(function, parameter)
            elif not directions & {"out", "inout"}:
                fresh = fresh or FreshNames(program)
                prologue += _flatten_input(
                    program, parameter, fields, fresh, function.body
                )
        fields = _interface_fields(function.return_type, structs, target)
        if fields is not None:
            fresh = fresh or FreshNames(program)
            _flatten_output(program, function, fields, fresh)
        if prologue:
            function.body.statements[:0] = prologue
        vertex_inputs |= passed


def _nested_fields(type_node, structs):
    """The fields of a structure that holds other structures, or ``None``."""
    struct = structs.get(type_name(type_node))
    if struct is None or not any(
        _element(member.member_type)[0] in structs for member in struct.members
    ):
        return None
    return _fields(struct, structs, (), 0, frozenset())


def _interface_fields(type_node, structs, target, shared=()):
    """The fields to give a flat structure of their own, or ``None`` to keep the source's structure."""
    if type_name(type_node) in shared and type_name(type_node) in structs:
        return _fields(structs[type_name(type_node)], structs, (), 0, frozenset())
    if target not in _TARGETS:
        return None
    fields = _nested_fields(type_node, structs)
    return fields if fields is not None and _links_by_field(fields, target) else None


def _links_by_field(fields, target):
    """Whether a nested field states how it links: without one, ``target`` links the structures by name."""
    linking = [
        name
        for path, member, _attributes in fields
        if len(path) > 1
        and (name := semantic(member) or explicit_location(member)) is not None
    ]
    if target in SPIRV_TARGETS:
        # SPIR-V output finds the built-ins of a nested structure itself.
        return any(not str(name).startswith("gl_") for name in linking)
    return bool(linking)


def _flat_structure(program, source_type, fields, fresh):
    """A new structure with one member per field, and the ``(path, member name)`` of each."""
    names, members, places = set(), [], []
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
        places.append((path, name))
    flat = A.StructNode(fresh(f"{type_name(source_type)}_fields"), members)
    program.structs.append(flat)
    return flat, places


def _place(name, path):
    """The field ``path`` leads to in the variable ``name``."""
    target = A.IdentifierNode(name)
    for step in path:
        target = (
            A.ArrayAccessNode(target, int_literal(step))
            if isinstance(step, int)
            else A.MemberAccessNode(target, step)
        )
    return target


def _read_by_member(body, name):
    """Whether ``body`` uses the variable ``name`` only through its members."""
    return all(
        isinstance(parent, A.MemberAccessNode)
        for parent, _field, _key, node in slots(body)
        if isinstance(node, A.IdentifierNode) and node.name == name
    )


def _assignment(target, value):
    return A.ExpressionStatementNode(A.AssignmentNode(target, value))


def _flatten_input(program, parameter, fields, fresh, body):
    """Point ``parameter`` at a new flat structure; returns the statements that rebuild the source's value."""
    source, source_type = parameter.name, parameter.param_type
    flat, places = _flat_structure(program, source_type, fields, fresh)
    parameter.param_type = A.NamedType(flat.name)
    if all(path == (name,) for path, name in places) and _read_by_member(body, source):
        return []
    parameter.name = fresh(f"{source}_fields")
    return [
        A.VariableNode(source, source_type),
        *(
            _assignment(_place(source, path), _place(parameter.name, (name,)))
            for path, name in places
        ),
    ]


def _flatten_output(program, function, fields, fresh):
    """Return a new flat structure from ``function``, copied from the source's value at each ``return``."""
    source_type = function.return_type
    flat, places = _flat_structure(program, source_type, fields, fresh)
    function.return_type = A.NamedType(flat.name)
    result = fresh("stage_fields")
    for statement in list(returns(function.body)):
        replacement = []
        if isinstance(statement.value, A.IdentifierNode):
            value = statement.value.name
        else:
            value = fresh("stage_value")
            replacement.append(
                A.VariableNode(
                    value, copy.deepcopy(source_type), initial_value=statement.value
                )
            )
        replacement += [
            _assignment(_place(result, (name,)), _place(value, path))
            for path, name in places
        ]
        replacement.append(A.ReturnNode(A.IdentifierNode(result)))
        replace_statement(function.body, statement, replacement)
    # One local for every return, never used as a whole before it, lets GLSL output write its variables directly.
    function.body.statements.insert(0, A.VariableNode(result, A.NamedType(flat.name)))


def _element(member_type):
    """The element type name of a possibly arrayed type, and its extents."""
    extents = []
    while isinstance(member_type, A.ArrayType):
        extents.append(literal_int(member_type.size))
        member_type = member_type.element_type
    return type_name(member_type), extents


def _fields(struct, structs, path, element, seen, interpolation=()):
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
            attributes = _with_interpolation(attributes, interpolation)
            found.append(((*path, member.name), member, attributes))
            continue
        if semantic(member) is not None or explicit_location(member) is not None:
            return None
        if len(extents) > 1 or None in extents or (extents and element):
            return None
        for index in range(extents[0] if extents else 1):
            steps = (*path, member.name, *([index] if extents else []))
            fields = _fields(
                inner,
                structs,
                steps,
                element or index,
                seen,
                _with_interpolation(list(member.attributes or []), interpolation),
            )
            if fields is None:
                return None
            found += fields
    return found


def _with_interpolation(attributes, outer):
    """``attributes``, with the interpolation of the enclosing member where they state none."""
    if any(attribute.name.lower() in INTERPOLATION for attribute in attributes):
        return attributes
    return attributes + [
        copy.deepcopy(attribute)
        for attribute in outer
        if attribute.name.lower() in INTERPOLATION
    ]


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
