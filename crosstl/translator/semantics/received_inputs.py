"""Give an entry point another form of an input than the one its body reads.

Some inputs reach a stage in a form that its source does not know, or not at all. :func:`receive_apart` then declares
the parameter, or the members of its structure, as the target delivers them and keeps the declared variable as a local
one that the first statements fill. The rest of the entry point and the functions it calls stay as they are.
"""

from __future__ import annotations

from .. import ast as A
from .argument_buffer_data import _type_names
from .builtin_input_reads import _declared, _fresh, _program_names
from .hub_types import iter_functions, iter_structs
from .nested_stage_interfaces import assign, interface_type_names
from .stage_varyings import int_literal

__all__ = [
    "receive_apart",
    "release_structure",
    "structure_users",
    "stage_uses_structure",
]


def receive_apart(program, structs, entry, parameter, received, value):
    """Let ``entry`` receive ``parameter`` in the form that ``received`` gives.

    ``received(declaration)`` returns the new declaration of the parameter, or of each member when its type is one of
    ``structs``: a new node, or ``None`` for an input that is not received. ``value(declaration, place)`` returns what
    the declared one then holds: an expression, or a list with one expression for each element of an array.
    ``place`` names the received input, and is ``None`` without one.

    Returns the name of the new parameter, or ``None`` if nothing is received.
    """
    name, declared = parameter.name, parameter.param_type
    struct = structs.get(getattr(declared, "name", None))
    taken = _program_names(program) | _declared(entry)
    fresh = _fresh(f"received_{name}", taken)
    local = A.IdentifierNode(name)
    if struct is None:
        taking = received(parameter)
        place = None if taking is None else A.IdentifierNode(fresh)
        filled = value(parameter, place)
        if isinstance(filled, list):
            statements = [A.VariableNode(name, declared), *_stores(local, filled)]
        else:
            statements = [A.VariableNode(name, declared, filled)]
    else:
        statements, members = [A.VariableNode(name, declared)], []
        for member in struct.members:
            node, place = received(member), None
            if node is not None:
                members.append(node)
                place = A.MemberAccessNode(A.IdentifierNode(fresh), node.name)
            statements += _stores(
                A.MemberAccessNode(local, member.name), value(member, place)
            )
        taking = None
        if members:
            used = taken | {s.name for s in program.structs or []} | set(structs)
            other = A.StructNode(_fresh(f"Received{struct.name}", used), members)
            _insert_after(program, struct, other)
            structs[other.name] = other
            taking = A.ParameterNode(fresh, A.NamedType(other.name))
            taking.attributes = list(parameter.attributes or [])
            taking.qualifiers = list(parameter.qualifiers or [])
    entry.body.statements[:0] = statements
    index = next(i for i, p in enumerate(entry.parameters) if p is parameter)
    if taking is None:
        entry.parameters.pop(index)
        return None
    taking.name = fresh
    entry.parameters[index] = taking
    return fresh


def _stores(place, value):
    """The statements that store ``value``, an expression or the elements of an array, in ``place``."""
    if not isinstance(value, list):
        return [assign(place, value)]
    return [
        assign(A.ArrayAccessNode(place, int_literal(index)), element)
        for index, element in enumerate(value)
    ]


def _insert_after(program, struct, other):
    stages = getattr(program, "stages", None) or {}
    holders = [program.structs]
    holders += [
        getattr(stage, "local_structs", None) or []
        for stage in (stages.values() if isinstance(stages, dict) else stages)
    ]
    for holder in holders:
        for index, candidate in enumerate(holder):
            if candidate is struct:
                holder.insert(index + 1, other)
                return


def _containers(program, name):
    """The structure itself and all structures that contain it, including through arrays."""
    parents = {}
    for struct in iter_structs(program):
        for member in struct.members or []:
            for inner in _type_names(member.member_type):
                parents.setdefault(inner, set()).add(struct.name)
    seen, pending = {name}, [name]
    while pending:
        more = parents.get(pending.pop(), set()) - seen
        pending.extend(more)
        seen.update(more)
    return seen


def stage_uses_structure(program, struct, *, without=frozenset()):
    """Does a stage outside ``without`` still use the semantics of this structure?"""
    types = interface_type_names(program, without=without)
    return struct.name in types or not types.isdisjoint(
        _containers(program, struct.name)
    )


def release_structure(program, struct) -> None:
    """Remove what places the members of ``struct`` between stages, if no entry point takes it any more."""
    if not stage_uses_structure(program, struct):
        for member in struct.members:
            member.attributes, member.qualifiers = [], []


def structure_users(program, name):
    """The functions of ``program`` that take, return or declare a value of the structure ``name``."""

    containing = _containers(program, name)
    users = []
    for function in iter_functions(program):
        kinds = [function.return_type]
        kinds += [parameter.param_type for parameter in function.parameters or []]
        if function.body is not None:
            kinds += [
                node.var_type
                for node in function.body.walk()
                if isinstance(node, A.VariableNode)
            ]
        if any(not containing.isdisjoint(_type_names(kind)) for kind in kinds):
            users.append(function)
    return users
