"""Locations for the varyings that a language links by name or by semantic.

Metal hands a member of a vertex or mesh function's output to the member of the fragment function's ``[[stage_in]]``
structure with the same ``[[user(KEY)]]`` attribute, or with the same name when neither has one (Metal Shading Language
Specification, "Vertex-Fragment Signature Matching"). The two structures may order their members differently, and the
fragment function may leave some out. GLSL, SPIR-V, WGSL and Slang link by location, HLSL by semantic, and a member that
states neither takes the next location of its own structure, so the stages disagreed as soon as the structures did::

    struct Out { float4 p [[position]]; float2 uv; float3 normal; };     // uv 0, normal 1
    struct In  { float3 normal; };                                       // normal 0: it read uv

GLSL output links a member without a location by its name, which ``[[user(KEY)]]`` lets the structures choose freely.

HLSL, Slang and CrossGL link by semantic, whatever the members are called. Only the classic semantics have fixed
locations (:func:`..codegen.stage_io_semantic_locations.semantic_location`); ``WORLDPOS``, ``NORMAL1`` or
``TEXCOORD8`` took the next one of their own structure too. A matrix or an array covers a semantic index for each
location, so ``float3x3 frame : NORMAL`` ran over ``TANGENT``, which is another varying.

:func:`link_stage_varyings` then states a location for every such member, one for each key of the program. The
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
from .linked_varyings import exchanged_type
from .stage_varyings import (
    GLSL_TARGETS,
    allocate_locations,
    attribute_text,
    builtin,
    explicit_location,
    int_literal,
    is_linked_by_name,
    is_system_value,
    literal_int,
    location_span,
    member_type,
    semantic,
    semantic_location,
    stage_name,
    stages,
    type_name,
)

__all__ = ["is_loose_varying", "link_stage_varyings"]

# In CrossGL too, members that state no location link by name: GLSL output has always read it so.
_NAMES_LINK = frozenset({"metal", "cgl", "crossgl"})
_SEMANTICS_LINK = frozenset({"cgl", "crossgl", "directx", "hlsl", "slang"})
# These print the keys themselves.
_LINKS_BY_KEY = frozenset({"metal", "cgl", "crossgl"})
_LINKS_BY_SEMANTIC = frozenset({"directx", "hlsl"})
# GLSL links two variables of one type only, whatever locations they have.
_LINKS_BY_TYPE = GLSL_TARGETS | {"webgl", "gles", "essl"}
_VERTEX_STAGES = frozenset({"vertex", "tessellation_evaluation"})
_MESH_OUTPUTS = frozenset({"vertices", "primitives"})
# The stages in the order in which values pass through them.
_ORDER = {
    name: rank
    for rank, name in enumerate(
        [
            "vertex",
            "tessellation_control",
            "tessellation_evaluation",
            "geometry",
            "mesh",
            "fragment",
        ]
    )
}
_SEMANTIC = re.compile(r"([A-Za-z_][A-Za-z0-9_]*?)([0-9]*)")
# The attributes of a parameter that the host binds.
_BOUND = frozenset(
    "binding buffer group register sampler set space texture vk_binding".split()
)
_NAMED_LOCATION = re.compile(r"locn?([0-9]+)(?:_([0-3]))?")


class _Varying(NamedTuple):
    member: object
    key: tuple  # What links it: the kind of its key, a name, and the index of a semantic.
    location: int  # Where the generators place it now.
    span: int
    rows: int  # The indices of its semantic that it covers.
    named: object  # The location and component its key names, or ``None``.
    owner: str  # The structure that a stage exchanges with it, or ``None``.

    @property
    def slots(self):
        kind, name, index = self.key
        return [
            (kind, name, index + row if index is not None else None)
            for row in range(self.rows)
        ]


def _attribute(node, name):
    for attribute in getattr(node, "attributes", None) or []:
        if str(getattr(attribute, "name", "")).lower() == name:
            return attribute
    return None


def _key(member, by_semantic):
    """What links ``member``: its ``@user(KEY)``, its semantic, or its name."""
    arguments = getattr(_attribute(member, "user"), "arguments", None) or []
    if len(arguments) == 1:
        return "user", attribute_text(arguments[0]), None
    stated = semantic(member)
    if semantic_location(stated) is None and not by_semantic:
        return "name", member.name, None
    named = _SEMANTIC.fullmatch(stated or "")
    if named is None:
        return "name", member.name, None
    return "semantic", named[1].upper(), int(named[2] or 0)


def _named_location(member, key):
    """The location and component that the key of ``member`` names, or ``None``."""
    if key[0] == "semantic":
        fixed = explicit_location(member)
        return None if fixed is None else (fixed, 0)
    named = _NAMED_LOCATION.fullmatch(key[1]) if key[0] == "user" else None
    if named:
        return int(named[1]), int(named[2] or 0)
    fixed = _stated_location(member)
    return None if fixed is None else (fixed, 0)


class _Interface:
    """The user varyings that a stage writes, or that it reads."""

    def __init__(self, rank, parts, structs, by_name, by_semantic, positions, target):
        self.rank = rank
        members, owners = [], {}
        for part in parts:
            loose = isinstance(part, A.ParameterNode)
            members.append([part] if loose else _innermost(part, structs))
            for member in () if loose else members[-1] or ():
                owners[id(member)] = part.name
        # Whether each key names one member, whose location is known.
        self.settled = None not in members
        # Primitive outputs take the locations after those of the vertices.
        placed = [
            member
            for member in itertools.chain.from_iterable(filter(None, members))
            if not _is_built_in(member) and id(member) not in positions
        ]
        # slangc counts on from member to member, whatever their semantics are.
        fixed = explicit_location if target == "slang" else _stated_location
        locations = allocate_locations(
            [(fixed(member), _span(member)) for member in placed]
        )
        self.varyings = [
            _Varying(
                member,
                key,
                location,
                _span(member),
                _rows(member) if key[2] is not None else 1,
                _named_location(member, key),
                owners.get(id(member)),
            )
            for member, location in zip(placed, locations)
            if (key := _key(member, by_semantic))[0] != "name" or by_name
        ]
        self.fixed = False  # Whether the members have to keep their locations.
        # Each key that a varying covers, with the varying and the place in it.
        self.slots = {
            slot: (item, row)
            for item in self.varyings
            for row, slot in enumerate(item.slots)
        }
        if len(self.slots) != sum(item.rows for item in self.varyings):
            self.settled = False
        self.loose = any(isinstance(part, A.ParameterNode) for part in parts)
        self.several = sum(isinstance(part, A.StructNode) for part in parts) > 1

    def overlaps(self):
        """Whether two of the varyings would share a location: ``float3x3 frame : NORMAL`` runs over ``TANGENT``."""
        taken = [
            item.location + offset
            for item in self.varyings
            for offset in range(item.span)
        ]
        return len(set(taken)) != len(taken)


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


def _rows(member):
    """The indices of its semantic that ``member`` covers: HLSL counts the rows of a ``row_major`` matrix."""
    kind, count = member_type(member), 1
    while isinstance(kind, A.ArrayType):
        count *= max(literal_int(kind.size) or 1, 1)
        kind = kind.element_type
    if isinstance(kind, A.MatrixType) and _attribute(member, "row_major"):
        return count * int(kind.rows)
    return _span(member)


def _structures(types, structs):
    names = []
    for kind in types:
        kind = exchanged_type(kind)
        name = type_name(kind) if isinstance(kind, A.NamedType) else None
        if name in structs and name not in names:
            names.append(name)
    return [structs[name] for name in names]


def is_loose_varying(parameter, built_in=False):
    """Whether ``parameter`` is one varying by itself: ``float2 uv : UV`` instead of a structure's member.

    With ``built_in``, a value like ``SV_Position`` is one too.
    """
    kind = parameter.param_type
    while isinstance(kind, A.ArrayType):
        kind = kind.element_type
    return (
        isinstance(kind, (A.PrimitiveType, A.VectorType, A.MatrixType))
        and (built_in or not _is_built_in(parameter))
        and semantic(parameter) is not None
        and not any(
            str(getattr(attribute, "name", "")) in _BOUND
            or attribute.arguments
            and attribute.name not in ("component", "location")
            for attribute in parameter.attributes or []
        )
    )


def _parts(parameters, structs):
    """The structures and the loose varyings that ``parameters`` exchange, in their order."""
    parts = []
    for parameter in parameters:
        if is_loose_varying(parameter):
            parts.append(parameter)
        else:
            found = _structures([parameter.param_type], structs)
            parts += [struct for struct in found if struct not in parts]
    return parts


def _is_stream(parameter):
    return bool(getattr(parameter.param_type, "generic_args", None)) and str(
        type_name(parameter.param_type)
    ).endswith("Stream")


def _is_patch(parameter):
    return type_name(parameter.param_type) == "InputPatch"


def _directions(parameter):
    return {str(qualifier).lower() for qualifier in parameter.qualifiers or []}


def _exchanged(name, entry, structs, by_semantic):
    """What the stage ``name`` writes and reads: two lists of structures and loose parameters, or ``None``.

    A hull stage's outputs are not among them: :mod:`.tessellation_patches` links the domain stage to them.
    """
    parameters = getattr(entry, "parameters", None) or []
    if name == "mesh":
        roles = [
            parameter
            for parameter in parameters
            if any(_attribute(parameter, role) for role in _MESH_OUTPUTS)
        ]
        return _parts(roles, structs), None
    if name in _VERTEX_STAGES:
        outputs = [each for each in parameters if "out" in _directions(each)]
        results = _structures([entry.return_type], structs)
        return results + (_parts(outputs, structs) if by_semantic else []), None
    if name == "tessellation_control":
        patches = [each.param_type for each in parameters if _is_patch(each)]
        return None, _structures(patches, structs)
    if name == "geometry":
        streams = [each.param_type for each in parameters if _is_stream(each)]
        vertices = [
            each.param_type
            for each in parameters
            if isinstance(each.param_type, A.ArrayType)
        ]
        return _structures(streams, structs), _structures(vertices, structs)
    if name == "fragment":
        inputs = [
            each for each in parameters if not {"out", "inout"} & _directions(each)
        ]
        return None, (
            _parts(inputs, structs)
            if by_semantic
            else _structures([each.param_type for each in inputs], structs)
        )
    return None, None


def _interfaces(program, by_name, by_semantic, target):
    """The interfaces of the stages that write varyings, and of those that read them."""
    writing, reading, bound, positions = [], [], set(), set()
    first = min(
        (_ORDER.get(stage_name(stage), 9) for stage in stages(program)), default=0
    )
    for stage in stages(program):
        entry = getattr(stage, "entry_point", None)
        if entry is None:
            continue
        name = stage_name(stage)
        # Only graphics stages can exchange varyings. Gathering structs walks
        # every stage, even in a library containing thousands of compute entries.
        if name not in _ORDER:
            continue
        structs = {
            struct.name: struct
            for struct in [
                *iter_structs(program),
                *(getattr(stage, "local_structs", None) or []),
            ]
        }
        if name in _VERTEX_STAGES:
            # The host binds the members of a vertex function's input by the locations they have.
            types = [
                parameter.param_type
                for parameter in getattr(entry, "parameters", None) or []
                if "out" not in _directions(parameter)
            ]
            for struct in _structures(types, structs):
                bound.update(id(member) for member in struct.members or [])
        written, read = _exchanged(name, entry, structs, by_semantic)
        if read and _ORDER[name] == first and name != "fragment":
            # The stage before is in another file, and follows the order of its own structure.
            bound.update(
                id(member) for part in read for member in getattr(part, "members", ())
            )
        if written:
            writing.append((_ORDER[name], written, structs))
            positions.add(
                id(
                    _implied_position(
                        [part for part in written if isinstance(part, A.StructNode)]
                    )
                )
            )
        if read:
            reading.append((_ORDER[name], read, structs))
    found = []
    for stage_parts in (writing, reading):
        interfaces = [
            _Interface(rank, parts, structs, by_name, by_semantic, positions, target)
            for rank, parts, structs in stage_parts
        ]
        found.append([item for item in interfaces if item.varyings and item.settled])
        for interface in found[-1]:
            interface.fixed = any(
                id(item.member) in bound for item in interface.varyings
            )
    return found


def _disagree(writer, reader, target):
    """Whether ``reader`` can follow ``writer`` in the source, and ``target`` would not link them alike."""
    pairs = []
    for item in reader.varyings:
        written, row = writer.slots.get(item.slots[0], (None, 0))
        if written is None:
            return False
        if item.key[0] != "semantic" or target not in _LINKS_BY_SEMANTIC:
            pairs.append((written, row, item))
    return any(
        written.location + row != item.location
        or target in _LINKS_BY_TYPE
        and written.rows != item.rows
        or target in GLSL_TARGETS
        and is_linked_by_name(item.member)
        and (written.member.name != item.member.name or writer.loose or reader.loose)
        for written, row, item in pairs
    )


def _joined(interfaces, seeds):
    """The interfaces that share a key with one of ``seeds``, or with another interface that does."""
    found, rest = list(seeds), [item for item in interfaces if item not in seeds]
    keys = {key for interface in found for key in interface.slots}
    grown = True
    while grown:
        grown = False
        for interface in list(rest):
            if keys & interface.slots.keys():
                rest.remove(interface)
                found.append(interface)
                keys |= interface.slots.keys()
                grown = True
    return found


class _Run:
    """Varyings that share the indices of a semantic: ``float4 n[2] : FOO`` and ``float4 b : FOO1``.

    They get one run of locations, in the order of the indices. Any other varying is a run by itself.
    """

    def __init__(self, item):
        self.kind, self.name, self.first = item.key
        self.end = None if self.first is None else self.first + item.rows
        self.items = [item]
        self.beside = []
        self.place = None

    @property
    def span(self):
        return max(self._offset(item) + item.span for item in self.items)

    def _offset(self, item):
        return 0 if self.first is None else item.key[2] - self.first

    def takes(self, item):
        """Add ``item`` when it covers an index of this run; the items come in the order of their indices."""
        kind, name, index = item.key
        if (kind, name) != (self.kind, self.name):
            return False
        if index is not None:
            if index >= self.end:
                return False
            self.end = max(self.end, index + item.rows)
        self.items.append(item)
        return True

    def locate(self, item):
        location, component = self.place
        return location + self._offset(item), component

    def put(self, item, place):
        """Place the run so that ``item`` lies at ``place``."""
        self.place = place[0] - self._offset(item), place[1]

    def is_free(self, start):
        """Whether the run can start at ``start`` without a location of another one in the same interface."""
        return start >= 0 and all(
            other.place is None
            or other.place[0] + other.span <= start
            or start + self.span <= other.place[0]
            for other in self.beside
        )


def _runs(interfaces):
    """The runs of the varyings of ``interfaces``, in the order in which these declare them."""
    items = [item for interface in interfaces for item in interface.varyings]
    found = {}
    for item in sorted(items, key=lambda item: (item.key[:2], item.key[2] or 0)):
        runs = found.setdefault(item.key[:2], [])
        if not runs or not runs[-1].takes(item):
            runs.append(_Run(item))
    of = {
        id(item): run for runs in found.values() for run in runs for item in run.items
    }
    for interface in interfaces:
        runs = list(
            {
                id(run): run for item in interface.varyings for run in [of[id(item)]]
            }.values()
        )
        for run in runs:
            run.beside += [other for other in runs if other is not run]
    return list({id(run): run for item in items for run in [of[id(item)]]}.values()), of


def _place(interfaces):
    """Give each run a location: two varyings of one interface never share one that no key names."""
    runs, of = _runs(interfaces)
    for interface in interfaces:
        for item in interface.varyings:
            if item.named:
                of[id(item)].put(item, item.named)
            elif interface.fixed:
                of[id(item)].put(item, (item.location, 0))
    for run in runs:
        classic = semantic_location(f"{run.name}{run.first}")
        if run.place is None and classic is not None and run.is_free(classic):
            run.place = classic, 0
    allocated = []
    for run in runs:
        if run.place is None:
            # As :func:`allocate_locations` counts, which places the structures of another file.
            start = max(
                [
                    other.place[0] + other.span
                    for other in run.beside
                    if other in allocated
                ],
                default=0,
            )
            run.place = next(filter(run.is_free, itertools.count(start))), 0
            allocated.append(run)
    return of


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


def _apart(runs):
    """The structures with an array or a matrix that another stage exchanges in other pieces."""
    return frozenset(
        item.owner
        for run in runs
        if len({(item.key, item.rows) for item in run.items}) > 1
        for item in run.items
        if item.owner is not None
    )


def link_stage_varyings(program, source, target) -> frozenset:
    """Give the varyings of ``program`` that its language links by name or semantic one location in every stage.

    Returns the structures whose arrays and matrices have to be exchanged in parts: OpenGL does not link
    ``out vec4 n[2]`` to an ``in vec4`` that reads its second element.
    """
    source, target = str(source or "").lower(), str(target or "").lower()
    if target in _LINKS_BY_KEY or not isinstance(program, A.ShaderNode):
        return frozenset()
    writers, readers = _interfaces(
        program, source in _NAMES_LINK, source in _SEMANTICS_LINK, target
    )
    interfaces = [*writers, *readers]
    seeds = [
        interface
        for writer in writers
        for reader in readers
        if writer.rank < reader.rank and _disagree(writer, reader, target)
        for interface in (writer, reader)
    ]
    has_mesh = any(stage_name(stage) == "mesh" for stage in stages(program))
    if target not in _LINKS_BY_SEMANTIC:
        seeds += [
            interface
            for interface in interfaces
            if interface.overlaps()
            # The generators number parameters one after the other, without the fixed locations of later ones.
            or interface.loose
            and target not in GLSL_TARGETS
            and any(
                _stated_location(item.member) is None for item in interface.varyings
            )
            or any(
                item.named and item.named != (item.location, 0)
                for item in interface.varyings
            )
            # The generators do not number the primitive inputs of a fragment stage as they do a mesh stage's outputs.
            or interface.several
            and target != "slang"
            and has_mesh
            and any(
                _stated_location(item.member) is None for item in interface.varyings
            )
        ]
    if not seeds:
        return frozenset()
    seeds = [item for i, item in enumerate(seeds) if item not in seeds[:i]]
    interfaces = _joined(interfaces, seeds)
    if any(
        explicit_location(item.member) is not None
        or item.key[0] == "semantic"
        and target in _LINKS_BY_SEMANTIC
        for interface in interfaces
        for item in interface.varyings
    ):
        return frozenset()
    runs = _place(interfaces)
    for interface in interfaces:
        for item in () if interface.fixed else interface.varyings:
            _state(item.member, *runs[id(item)].locate(item))
    between = {stage_name(stage) for stage in stages(program)} - {"vertex", "fragment"}
    if between or target not in _LINKS_BY_TYPE:
        return frozenset()
    return _apart(runs.values())
