"""Structures that lie in an HLSL buffer and also pass between the stages, for Metal output.

HLSL lets one structure do both::

    struct Vertex { float4 position : SV_Position; float3 normal : NORMAL; };
    StructuredBuffer<Vertex> vertices;
    Vertex main(uint id : SV_VertexID) { return vertices[id]; }

Metal output declares the structure of a buffer with packed members and padding, so that its members lie where HLSL puts
them. Such members take no ``[[position]]`` or ``[[user(...)]]``, so the stages need a structure of their own.
:func:`stored_structures` names the ones concerned, and :mod:`.nested_stage_interfaces` separates them for vertex and
fragment functions. :func:`separate_mesh_outputs` does so for the vertices and primitives that a mesh function writes.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.glsl_block_layout import METAL_LAYOUT, declared_buffer_layout
from ..codegen.hlsl_buffer_layout import HLSL_BUFFER_LAYOUTS
from .argument_buffer_data import _type_names
from .rewrite import clone
from .stage_varyings import replace_statement, slots, stages

__all__ = ["mesh_output_parameters", "separate_mesh_outputs", "stored_structures"]

_OUTPUT_ARRAYS = frozenset({"vertices", "primitives"})


def stored_structures(program):
    """The names of the structures that Metal output lays out as HLSL does, because a buffer holds them."""
    held = []
    owners = [program, *stages(program)]
    for owner in owners:
        for field in ("cbuffers", "local_cbuffers"):
            for block in getattr(owner, field, None) or []:
                if declared_buffer_layout(block.attributes) != METAL_LAYOUT:
                    held += [member.member_type for member in block.members]
        for field in ("global_variables", "local_variables"):
            for variable in getattr(owner, field, None) or []:
                if (
                    declared_buffer_layout(getattr(variable, "attributes", None))
                    in HLSL_BUFFER_LAYOUTS
                ):
                    held.append(getattr(variable, "var_type", None))
    if not held:
        return frozenset()
    members = {
        struct.name: [member.member_type for member in struct.members]
        for owner in owners
        for field in ("structs", "local_structs")
        for struct in getattr(owner, field, None) or []
        if isinstance(struct, A.StructNode)
    }
    found, pending = set(), [name for kind in held for name in _type_names(kind)]
    while pending:
        name = pending.pop()
        if name in members and name not in found:
            found.add(name)
            pending += [inner for kind in members[name] for inner in _type_names(kind)]
    return frozenset(found)


def mesh_output_parameters(entry):
    """The parameters of a mesh entry point that hold the vertices and the primitives it writes."""
    return [
        parameter
        for parameter in entry.parameters or []
        if isinstance(parameter.param_type, A.ArrayType)
        and _OUTPUT_ARRAYS
        & {
            *(str(name).lower() for name in parameter.qualifiers or []),
            *(str(a.name).lower() for a in parameter.attributes or []),
        }
    ]


def separate_mesh_outputs(entry, parameter, interface, places, fresh, copies):
    """Give ``parameter`` of a mesh entry point elements of the structure ``interface``, and convert what it is assigned.

    Returns the first use that is neither an assignment to an element nor one to a member of it, or ``None``.
    """
    declared = clone(parameter.param_type.element_type)
    renamed = {place: flat for flat, place, _count in places}
    writes, members, accesses = [], [], set()
    for parent, field, _key, node in slots(entry.body):
        if not (
            isinstance(node, A.ArrayAccessNode)
            and isinstance(node.array_expr, A.IdentifierNode)
            and node.array_expr.name == parameter.name
        ):
            continue
        accesses.add(id(node.array_expr))
        if isinstance(parent, A.MemberAccessNode):
            if (parent.member,) not in renamed:
                return node
            members.append(parent)
        elif isinstance(parent, A.AssignmentNode) and field == "target":
            writes.append(parent)
        else:
            return node
    for _parent, _field, _key, node in slots(entry.body):
        if isinstance(node, A.IdentifierNode) and node.name == parameter.name:
            if id(node) not in accesses:
                return node
    statements = {
        id(node.expression): node
        for *_slot, node in slots(entry.body)
        if isinstance(node, A.ExpressionStatementNode)
    }
    if any(id(write) not in statements or write.operator != "=" for write in writes):
        return parameter
    for access in members:
        access.member = renamed[(access.member,)]
    for write in writes:
        source, result = fresh("stage_value"), fresh("stage_output")
        replacement = [
            A.VariableNode(source, clone(declared), write.value),
            A.VariableNode(result, A.NamedType(interface)),
            *copies(source, result, places, inward=False),
            A.ExpressionStatementNode(
                A.AssignmentNode(write.target, A.IdentifierNode(result))
            ),
        ]
        replace_statement(entry.body, statements[id(write)], [A.BlockNode(replacement)])
    parameter.param_type = A.ArrayType(
        A.NamedType(interface), parameter.param_type.size
    )
    return None
