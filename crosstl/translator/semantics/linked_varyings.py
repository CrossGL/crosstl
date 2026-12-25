"""Varyings that OpenGL links by name, in the stages lowered from an HLSL-style interface.

GLSL output declares a user varying whose semantic has no fixed location (``WORLDPOS``, or none at all, as in most
Metal structures) under its member's name and links it by that name. A lowered hull, domain or geometry stage declares
the varyings it exchanges with the ordinary stages in the same way (:func:`.stage_varyings.neighbour_varying`), at
module scope, while its functions still use names of their own:

* :func:`release_linked_names` renames the locals and parameters that would hide such a varying;
* a geometry stage often receives and emits a member of the same name, which one GLSL shader cannot declare twice.
  :func:`locate_geometry_varyings` then gives the varyings of the vertex, geometry and fragment stages of the program
  a location each, by semantic, as HLSL links them. It needs all three stages: a stage translated on its own from
  another source would still link by name.
"""

from __future__ import annotations

from .. import ast as A
from .declaration_scopes import ScopedRenamer, declared_names, read_names
from .hub_types import iter_functions
from .stage_varyings import (
    int_literal,
    is_linked_by_name,
    location_span,
    member_type,
    semantic,
    stage_name,
    stages,
    taken_locations,
    type_name,
)

__all__ = ["locate_geometry_varyings", "release_linked_names"]


def _linked_members(structs):
    return [
        member
        for struct in structs
        for member in struct.members
        if is_linked_by_name(member)
    ]


def release_linked_names(program, stage, structs) -> None:
    """Rename what hides a by-name varying of ``structs`` in the functions ``stage`` can call."""
    names = {member.name for member in _linked_members(structs)}
    functions = [
        *(getattr(program, "functions", None) or []),
        *(getattr(stage, "local_functions", None) or []),
        stage.entry_point,
    ]
    taken = read_names(program) | declared_names(program) | names
    taken |= {str(function.name) for function in iter_functions(program)}
    renamer = ScopedRenamer(taken, lambda node: node.name in names)
    for function in functions:
        if not isinstance(getattr(function, "body", None), A.BlockNode):
            continue
        renames = {}
        for parameter in function.parameters or []:
            if parameter.name in names:
                renames[parameter.name] = renamer.fresh(parameter.name)
                parameter.name = renames[parameter.name]
        renamer.statements(function.body.statements or [], renames)


def _interface_structs(program, stage, structs):
    """The structures ``stage`` exchanges with a neighbour: a vertex stage returns one, a fragment stage takes them."""
    entry = getattr(stage, "entry_point", None)
    if entry is None:
        return []
    if stage_name(stage) == "vertex":
        types = [entry.return_type]
    else:
        types = [parameter.param_type for parameter in entry.parameters or []]
    return [
        structs[name]
        for name in map(type_name, types)
        if isinstance(name, str) and name in structs
    ]


def locate_geometry_varyings(program, structs, received, emitted) -> bool:
    """Give the by-name varyings around a geometry stage locations when it receives and emits one name.

    ``structs`` maps names to structures, ``received`` is the structure of an input vertex and ``emitted`` those of
    the output streams. Returns whether each such name could be told apart.
    """
    repeated = {member.name for member in _linked_members(received)} & {
        member.name for member in _linked_members(emitted)
    }
    if not repeated:
        return True
    neighbours = {
        name: [
            struct
            for stage in stages(program)
            if stage_name(stage) == name
            for struct in _interface_structs(program, stage, structs)
        ]
        for name in ("vertex", "fragment")
    }
    if not all(neighbours.values()):
        return False
    interface = {
        id(struct): struct
        for struct in [*received, *emitted, *sum(neighbours.values(), [])]
    }.values()
    taken = set().union(*(taken_locations(struct.members) for struct in interface))
    located = {}
    for member in _linked_members(interface):
        key = str(semantic(member) or member.name).lower()
        span = location_span(member_type(member))
        if key not in located:
            start = 0
            while not taken.isdisjoint(range(start, start + span)):
                start += 1
            taken.update(range(start, start + span))
            located[key] = (start, span)
        start, reserved = located[key]
        if span != reserved:
            return False
        member.attributes = [
            A.AttributeNode("location", [int_literal(start)]),
            *(member.attributes or []),
        ]
    return True
