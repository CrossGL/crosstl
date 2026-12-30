"""Varyings that OpenGL links by name, in the stages lowered from an HLSL-style interface.

GLSL output declares a user varying whose semantic has no fixed location (``WORLDPOS``, or none at all, as in most
Metal structures) under its member's name and links it by that name. A lowered hull, domain or geometry stage declares
the varyings it exchanges with the ordinary stages in the same way (:func:`.stage_varyings.neighbour_varying`), at
module scope, while its functions still use names of their own:

* :func:`release_linked_names` renames the locals and parameters that would hide such a varying;
* a geometry stage often receives and emits a member of the same name, which one GLSL shader cannot declare twice.
  :func:`locate_geometry_varyings` then gives the varyings of the vertex, geometry and fragment stages of the program
  a location each, by semantic, as HLSL links them. It needs all three stages: a stage translated on its own from
  another source would still link by name;
* a file that holds a tessellation stage and its neighbours is translated to one GLSL source with a section per stage,
  in which a varying of one name may be the output of one stage and the input of the next.
  :func:`locate_tessellation_varyings` gives those varyings locations in the same way.
"""

from __future__ import annotations

from .. import ast as A
from .declaration_scopes import ScopedRenamer, declared_names, read_names
from .hub_types import iter_functions
from .stage_varyings import (
    GLSL_TARGETS,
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

# Metal's attributes of fragment parameters that are no varyings.
_NO_VARYING = frozenset({"buffer", "color", "sampler", "stage_in", "texture"})

__all__ = [
    "exchanged_type",
    "locate_geometry_varyings",
    "locate_tessellation_varyings",
    "release_linked_names",
]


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


def exchanged_type(kind):
    """The structure type in a stage parameter or result: an array's element, or what a patch or stream holds."""
    if isinstance(kind, A.ArrayType):
        return exchanged_type(kind.element_type)
    arguments = getattr(kind, "generic_args", None)
    return arguments[0] if arguments else kind


def _interface_structs(program, stage, structs):
    """The structures ``stage`` exchanges with its neighbours.

    A vertex and a domain stage return one, a fragment stage takes them, a hull stage takes a patch of one, and a
    geometry stage takes an array of one and appends others to its streams.
    """
    entry = getattr(stage, "entry_point", None)
    if entry is None:
        return []
    if stage_name(stage) in ("vertex", "tessellation_evaluation"):
        types = [entry.return_type]
    else:
        types = [parameter.param_type for parameter in entry.parameters or []]
    names = [type_name(exchanged_type(kind)) for kind in types]
    return [
        structs[name] for name in names if isinstance(name, str) and name in structs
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
    return _locate([*received, *emitted, *sum(neighbours.values(), [])])


def _locate(structs, parameters=()) -> bool:
    """Give the by-name varyings of ``structs`` and the varying ``parameters`` locations by semantic.

    Returns whether every one got its location; otherwise none did.
    """
    interface = {id(struct): struct for struct in structs}.values()
    taken = set().union(*(taken_locations(struct.members) for struct in interface))
    located, starts = {}, []
    for member in [*_linked_members(interface), *parameters]:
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
        starts.append((member, start))
    for member, start in starts:
        member.attributes = [
            A.AttributeNode("location", [int_literal(start)]),
            *(member.attributes or []),
        ]
    return True


def _loose_inputs(stage, structs):
    """The parameters of a fragment entry that receive one by-name varying each."""
    return [
        parameter
        for parameter in stage.entry_point.parameters or []
        if type_name(parameter.param_type) not in structs
        and is_linked_by_name(parameter)
        and str(semantic(parameter) or "stage_in").lower() not in _NO_VARYING
    ]


def locate_tessellation_varyings(program, target) -> bool:
    """Give the by-name varyings around the tessellation stages of ``program`` locations, for one GLSL source.

    Every stage that exchanges them has to be in the program: a shader from another source links by name.
    """
    if str(target or "").lower() not in GLSL_TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return False
    present = {
        stage_name(stage): stage
        for stage in stages(program)
        if getattr(stage, "entry_point", None) is not None
    }
    if "tessellation_evaluation" not in present or "fragment" not in present:
        return False
    names = ["tessellation_evaluation", "geometry", "fragment"]
    if "tessellation_control" in present:
        names[:0] = ["vertex", "tessellation_control"]
    found, parameters = [], []
    for name in names:
        stage = present.get(name)
        if stage is None:
            continue
        structs = {
            struct.name: struct
            for struct in [
                *(program.structs or []),
                *(getattr(stage, "local_structs", None) or []),
            ]
            if isinstance(struct, A.StructNode)
        }
        exchanged = _interface_structs(program, stage, structs)
        if name == "fragment":
            parameters = _loose_inputs(stage, structs)
        elif not exchanged:
            return False
        found += exchanged
    if "vertex" in names and "vertex" not in present:
        return False
    return bool(_linked_members(found) or parameters) and _locate(found, parameters)
