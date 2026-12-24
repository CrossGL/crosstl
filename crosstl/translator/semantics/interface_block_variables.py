"""The members of a GLSL interface block as variables of the stage that uses it.

A GLSL geometry or tessellation stage groups its inputs and outputs in blocks (GLSL 4.60 section 4.3.9)::

    layout(location = 0) in VertexData { vec2 uv; flat uint id; } vertex_in[];

HLSL has no such block, and the rewrites of those stages (:mod:`.hlsl_geometry_streams` and
:mod:`..codegen.hlsl_glsl_tessellation`) take stage variables. :func:`split_interface_blocks` declares one per member,
``layout(location = 0) in vec2 vertex_in_uv[]``, and reads ``vertex_in[i].uv`` from ``vertex_in_uv[i]``. A member takes
its own location, else the one after the member before it, starting from the block's, as GLSL assigns them (section
4.4.1), so the stage still links with its neighbours.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import iter_functions
from .rewrite import clone, set_child
from .stage_varyings import (
    FreshNames,
    attribute_text,
    explicit_location,
    int_literal,
    location_span,
    slots,
)

__all__ = ["split_interface_blocks"]

_BLOCK = "glsl_interface_block"
_INSTANCE = "glsl_interface_instance"
_ARRAY = "glsl_interface_array"
_DIRECTIONS = {"in": "in", "out": "out", "input": "in", "output": "out"}


def _attributes(node, name):
    return [
        attribute
        for attribute in getattr(node, "attributes", None) or []
        if str(getattr(attribute, "name", "")) == name
    ]


def _arguments(node, name):
    return [
        argument
        for attribute in _attributes(node, name)
        for argument in attribute.arguments or []
    ]


def _variable_type(struct, member):
    array = _attributes(struct, _ARRAY)
    var_type = clone(member.member_type)
    for size in reversed((array[0].arguments or [None]) if array else []):
        var_type = A.ArrayType(var_type, None if size is None else clone(size))
    return var_type


def _variables(struct, name_of):
    """``{member name: variable}`` for the members of the block ``struct``."""
    qualifiers = [
        _DIRECTIONS.get(name.lower(), name.lower())
        for name in map(attribute_text, _arguments(struct, _BLOCK))
    ]
    location = explicit_location(struct)
    variables = {}
    for member in struct.members or []:
        own = explicit_location(member)
        location = location if own is None else own
        attributes = [
            clone(attribute)
            for attribute in member.attributes or []
            if str(attribute.name).lower() != "location"
        ]
        if location is not None:
            attributes.insert(0, A.AttributeNode("location", [int_literal(location)]))
            location += location_span(member.member_type)
        variables[member.name] = A.VariableNode(
            name_of(member.name),
            _variable_type(struct, member),
            attributes=attributes,
            qualifiers=[*(getattr(member, "qualifiers", None) or []), *qualifiers],
            source_location=getattr(struct, "source_location", None),
        )
    return variables


def _instance_access(node, instance):
    """The index of ``instance[index].member`` and whether ``node`` reads a member of ``instance`` at all."""
    if not isinstance(node, A.MemberAccessNode):
        return False, None
    owner, index = node.object_expr, None
    if isinstance(owner, A.ArrayAccessNode):
        owner, index = owner.array_expr, owner.index_expr
    return isinstance(owner, A.IdentifierNode) and owner.name == instance, index


def _split_instance(bodies, instance, variables):
    first = next(iter(variables.values()))
    for body in bodies:
        for parent, field, key, node in list(slots(body)):
            matches, index = _instance_access(node, instance)
            if matches and node.member in variables:
                value = A.IdentifierNode(variables[node.member].name)
                if index is not None:
                    value = A.ArrayAccessNode(value, index)
                set_child(parent, field, key, value)
        for _parent, _field, _key, node in slots(body):
            # ``instance.length()``: every member has as many elements.
            if isinstance(node, A.IdentifierNode) and node.name == instance:
                node.name = first.name


def _names(bodies):
    return {
        node.name
        for body in bodies
        for _p, _f, _k, node in slots(body)
        if isinstance(node, A.IdentifierNode)
    }


def split_interface_blocks(program, stage) -> int:
    """Declare the members of the blocks that ``stage`` uses as its variables; returns how many blocks it split.

    ``stage`` has to be the only one of ``program``: with others, a block could belong to any of them.
    """
    bodies = [function.body for function in iter_functions(program)]
    used, fresh = _names(bodies), FreshNames(program)
    split = []
    for struct in program.structs or []:
        if (
            not isinstance(struct, A.StructNode)
            or not _attributes(struct, _BLOCK)
            or str(struct.name).startswith("gl_")
            or not struct.members
        ):
            continue
        instance = next(map(attribute_text, _arguments(struct, _INSTANCE)), None)
        reached = {instance} if instance else {m.name for m in struct.members}
        if not reached & used:
            continue
        if instance:
            variables = _variables(
                struct, lambda name, instance=instance: fresh(f"{instance}_{name}")
            )
            _split_instance(bodies, instance, variables)
        else:
            variables = _variables(struct, str)
        stage.local_variables = [
            *(getattr(stage, "local_variables", None) or []),
            *variables.values(),
        ]
        split.append(struct)
    program.structs = [
        struct
        for struct in program.structs or []
        if not any(struct is found for found in split)
    ]
    return len(split)
