"""Locations for the varyings that Metal and CrossGL link by name.

Metal hands a member of a vertex or mesh function's output to the member of the fragment function's ``[[stage_in]]``
structure with the same ``[[user(KEY)]]`` attribute, or with the same name when neither has one (Metal Shading Language
Specification, "Vertex-Fragment Signature Matching"). The two structures may order their members differently, and the
fragment function may leave some out. GLSL, SPIR-V, WGSL and Slang link by location, HLSL by semantic, and a member that
states neither takes the next location of its own structure, so the stages disagreed as soon as the structures did::

    struct Out { float4 p [[position]]; float2 uv; float3 normal; };     // uv 0, normal 1
    struct In  { float3 normal; };                                       // normal 0: it read uv

GLSL output links a member without a location by its name, which ``[[user(KEY)]]`` lets the structures choose freely.

:func:`link_metal_varyings` then states a location for every such member, one for each key of the program. The
structures keep the locations of their order where all stages agree on them, except for a key that names a location:
SPIRV-Cross writes GLSL's ``layout(location = 2, component = 1)`` as ``user(locn2_1)``, naga WGSL's ``@location(2)`` as
``user(loc2)``, and the stage it links to may be in another file.
"""

from __future__ import annotations

import itertools
import re
from typing import NamedTuple

from .. import ast as A
from ..codegen.clip_position_defaults import is_default_clip_position_name
from .hub_types import iter_structs
from .stage_varyings import (
    GLSL_TARGETS,
    allocate_locations,
    attribute_text,
    builtin,
    explicit_location,
    int_literal,
    is_system_value,
    location_span,
    member_type,
    semantic,
    semantic_location,
    stage_name,
    stages,
    type_name,
)

__all__ = ["link_metal_varyings"]

# In CrossGL too, members that state no location link by name: GLSL output has always read it so.
_NAMES_LINK = frozenset({"metal", "cgl", "crossgl"})
# These print the keys themselves.
_LINKS_BY_KEY = frozenset({"metal", "cgl", "crossgl"})
_LINKS_BY_SEMANTIC = frozenset({"directx", "hlsl"})
_VERTEX_STAGES = frozenset({"vertex", "tessellation_evaluation"})
_MESH_OUTPUTS = frozenset({"vertices", "primitives"})
# Metal has none of these, and their own structures link the stages before and after them.
_BETWEEN = frozenset({"geometry", "tessellation_control"})
_NAMED_LOCATION = re.compile(r"locn?([0-9]+)(?:_([0-3]))?")


class _Varying(NamedTuple):
    member: object
    key: tuple
    location: int  # Where the generators place it now.
    span: int
    named: object  # The location and component its key names, or ``None``.


def _attribute(node, name):
    for attribute in getattr(node, "attributes", None) or []:
        if str(getattr(attribute, "name", "")).lower() == name:
            return attribute
    return None


def _key(member):
    """What links ``member``: its ``@user(KEY)``, a semantic that has a location, or its name."""
    arguments = getattr(_attribute(member, "user"), "arguments", None) or []
    if len(arguments) == 1:
        return "user", attribute_text(arguments[0])
    stated = semantic(member)
    if semantic_location(stated) is None:
        return "name", member.name
    return "semantic", stated.upper()


def _named_location(member, key):
    """The location and component that the key of ``member`` names, or ``None``."""
    named = _NAMED_LOCATION.fullmatch(key[1]) if key[0] == "user" else None
    if named:
        return int(named[1]), int(named[2] or 0)
    fixed = _stated_location(member)
    return None if fixed is None else (fixed, 0)


class _Interface:
    """The user varyings that a stage writes, or that a fragment function reads."""

    def __init__(self, types, structs, by_name, positions):
        members = [
            _innermost(struct, structs) for struct in _structures(types, structs)
        ]
        # Whether each key names one member, whose location is known.
        self.settled = None not in members
        # Primitive outputs take the locations after those of the vertices.
        placed = [
            member
            for member in itertools.chain.from_iterable(filter(None, members))
            if not _is_built_in(member) and id(member) not in positions
        ]
        locations = allocate_locations(
            [(_stated_location(member), _span(member)) for member in placed]
        )
        self.varyings = [
            _Varying(member, key, location, _span(member), _named_location(member, key))
            for member, location in zip(placed, locations)
            if (key := _key(member))[0] != "name" or by_name
        ]
        self.fixed = False  # Whether the members have to keep their locations.
        self.varyings_by_key = {item.key: item for item in self.varyings}
        if len(self.varyings_by_key) != len(self.varyings):
            self.settled = False


def _is_built_in(member):
    return builtin(member) is not None or is_system_value(member)


def _implied_position(structs):
    """The member that the generators take for the clip position by its name, as no member states one."""
    members = [
        member
        for struct in structs
        for member in struct.members or []
        if isinstance(member_type(member), A.VectorType)
        and member_type(member).size == 4
    ]
    if any(map(_is_built_in, members)):
        return None
    for member in members:
        named = is_default_clip_position_name(member.name) or member.name == "pos"
        if named and not member.attributes:
            return member
    return None


def _innermost(struct, structs, within=()):
    """The members of ``struct`` and of the structures it holds, or ``None`` for an array of structures."""
    found = []
    for member in struct.members or []:
        kind = member_type(member)
        array = isinstance(kind, A.ArrayType)
        while isinstance(kind, A.ArrayType):
            kind = kind.element_type
        inner = structs.get(type_name(kind)) if isinstance(kind, A.NamedType) else None
        if inner is None:
            found.append(member)
            continue
        if array or inner.name in within:
            return None
        members = _innermost(inner, structs, (*within, struct.name))
        if members is None:
            return None
        found += members
    return found


def _stated_location(member):
    fixed = explicit_location(member)
    return semantic_location(semantic(member)) if fixed is None else fixed


def _span(member):
    return location_span(member_type(member))


def _structures(types, structs):
    names = []
    for kind in types:
        while isinstance(kind, A.ArrayType):
            kind = kind.element_type
        name = type_name(kind) if isinstance(kind, A.NamedType) else None
        if name in structs and name not in names:
            names.append(name)
    return [structs[name] for name in names]


def _interfaces(program, by_name):
    """The interfaces of the stages that write varyings, and of those that read them."""
    writing, reading, bound, positions = [], [], set(), set()
    for stage in stages(program):
        entry = getattr(stage, "entry_point", None)
        if entry is None:
            continue
        name = stage_name(stage)
        parameters = getattr(entry, "parameters", None) or []
        structs = {
            struct.name: struct
            for struct in [
                *iter_structs(program),
                *(getattr(stage, "local_structs", None) or []),
            ]
        }
        types = [parameter.param_type for parameter in parameters]
        if name in _VERTEX_STAGES:
            # The host binds the members of a vertex function's input by the locations they have.
            for struct in _structures(types, structs):
                bound.update(id(member) for member in struct.members or [])
            types = [entry.return_type]
        elif name == "mesh":
            types = [
                parameter.param_type
                for parameter in parameters
                if any(_attribute(parameter, role) for role in _MESH_OUTPUTS)
            ]
        elif name != "fragment":
            continue
        if name == "fragment":
            reading.append((types, structs))
            continue
        writing.append((types, structs))
        positions.add(id(_implied_position(_structures(types, structs))))
    found = []
    for stage_types in (writing, reading):
        interfaces = [
            _Interface(types, structs, by_name, positions)
            for types, structs in stage_types
        ]
        found.append([item for item in interfaces if item.varyings and item.settled])
        for interface in found[-1]:
            interface.fixed = any(
                id(item.member) in bound for item in interface.varyings
            )
    return found


def _disagree(writer, reader, by_member_name):
    """Whether ``reader`` can follow ``writer`` in Metal and the target would not link them alike."""
    if not writer.varyings_by_key.keys() >= reader.varyings_by_key.keys():
        return False
    for key, read in reader.varyings_by_key.items():
        written = writer.varyings_by_key[key]
        if written.location != read.location:
            return True
        if (
            by_member_name
            and key[0] != "semantic"
            and written.member.name != read.member.name
        ):
            return True
    return False


def _joined(interfaces, seeds):
    """The interfaces that share a key with one of ``seeds``, or with another interface that does."""
    found, rest = list(seeds), [item for item in interfaces if item not in seeds]
    keys = {key for interface in found for key in interface.varyings_by_key}
    grown = True
    while grown:
        grown = False
        for interface in list(rest):
            if keys & interface.varyings_by_key.keys():
                rest.remove(interface)
                found.append(interface)
                keys |= interface.varyings_by_key.keys()
                grown = True
    return found


def _place(interfaces):
    """``key -> (location, component)``: two keys of one interface never share a slot."""
    placed, spans, beside = {}, {}, {}
    for interface in interfaces:
        for item in interface.varyings:
            spans[item.key] = max(spans.get(item.key, 1), item.span)
            beside.setdefault(item.key, set()).update(interface.varyings_by_key)
            if item.named:
                placed[item.key] = item.named
            elif interface.fixed:
                placed[item.key] = item.location, 0
    for interface in interfaces:
        for item in interface.varyings:
            if item.key in placed:
                continue
            taken = {
                location + offset
                for other in beside[item.key]
                if other in placed
                for location in placed[other][:1]
                for offset in range(spans[other])
            }
            start = 0
            while not taken.isdisjoint(range(start, start + spans[item.key])):
                start += 1
            placed[item.key] = start, 0
    return placed


def _state(member, location, component):
    attributes = [
        attribute
        for attribute in member.attributes or []
        if str(getattr(attribute, "name", "")).lower() not in {"user", "location"}
    ]
    stated = [A.AttributeNode("location", [int_literal(location)])]
    if component:
        stated.append(A.AttributeNode("component", [int_literal(component)]))
    member.attributes = [*stated, *attributes]


def link_metal_varyings(program, source, target) -> None:
    """Give the varyings of ``program`` that Metal links by name one location in every stage."""
    target = str(target or "").lower()
    if (
        target in _LINKS_BY_KEY
        or not isinstance(program, A.ShaderNode)
        or not _BETWEEN.isdisjoint(map(stage_name, stages(program)))
    ):
        return
    writers, readers = _interfaces(program, str(source or "").lower() in _NAMES_LINK)
    interfaces = [*writers, *readers]
    seeds = [
        interface
        for writer in writers
        for reader in readers
        if _disagree(writer, reader, target in GLSL_TARGETS)
        for interface in (writer, reader)
    ]
    if target not in _LINKS_BY_SEMANTIC:
        seeds += [
            interface
            for interface in interfaces
            if any(
                item.named and item.named != (item.location, 0)
                for item in interface.varyings
            )
        ]
    if not seeds:
        return
    seeds = [item for i, item in enumerate(seeds) if item not in seeds[:i]]
    interfaces = _joined(interfaces, seeds)
    if any(
        explicit_location(item.member) is not None
        or item.key[0] == "semantic"
        and target in _LINKS_BY_SEMANTIC
        for interface in interfaces
        for item in interface.varyings
    ):
        return
    placed = _place(interfaces)
    for interface in interfaces:
        for item in () if interface.fixed else interface.varyings:
            _state(item.member, *placed[item.key])
