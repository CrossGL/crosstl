"""Clip distances between the stages in Metal output.

HLSL declares clip distances as floats and float vectors with a semantic index each, and GLSL as one float array. A
fragment shader of either may read them. A Metal vertex function returns one ``float`` or ``float[N]`` with
``[[clip_distance]]``, and a fragment function has no such input (MSL 4.1 sections 5.2.3.3 and 5.2.3.4)::

    struct VSOut { float4 pos : SV_Position; float2 a : SV_ClipDistance0; float b : SV_ClipDistance1; };

    struct VSOutInterface {
        float4 pos [[position]];
        float clipDistances [[clip_distance]][3];  // a.x, a.y, b
        float clipDistance0 [[user(clip0)]];       // for the fragment shader
        ...

:func:`carry_clip_distances` gives the vertex functions such a structure where the declared one does not serve, and a
fragment shader that reads the distances one with the user varyings. The elements are in the order of the semantic
indices, as DXC packs them. The names ``clip0`` and so on are the ones SPIRV-Cross writes. A program whose fragment
shaders leave the distances alone needs no varyings. When importing a vertex shader on its own, keep the link to
a possible fragment shader in another file. Standalone CrossGL and Metal outputs declare their exact interface.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .. import ast as A
from ..codegen.stage_distance_layout import (
    distance_component_count,
    distance_semantic,
    distance_semantic_spelling,
)
from ..stage_utils import normalize_stage_name
from .nested_stage_interfaces import (
    StageInterfaces,
    assign,
    member_place,
    replace_returns,
)
from .rewrite import clone
from .stage_varyings import literal_int, slots, stages
from .written_stage_inputs import _declared_names, _entries, _unique

__all__ = [
    "ClipDistances",
    "carry_clip_distances",
    "clip_distance_members",
    "keep_clip_link",
    "clip_distances",
    "fragment_takes_clip_distances",
]

_CLIP = "gl_ClipDistance"
_CLIP_LINK = "cgl_clip_varyings"
_GLSL_TARGETS = frozenset({"opengl", "glsl"})
_ROLES = {
    "vertex": "output",
    "tessellation_evaluation": "output",
    "fragment": "input",
}
_VERTEX_STAGES = frozenset(stage for stage, role in _ROLES.items() if role == "output")


@dataclass
class ClipDistances:
    """The clip distances of a structure: for each, the members and indices that reach it."""

    members: frozenset = frozenset()
    elements: list = field(default_factory=list)
    # Whether one member of the structure is a float or a float array that Metal can take.
    plain: bool = True
    # Whether the first one has the semantic index 0, and whether it is the only one and a float array.
    starts: bool = True
    is_array: bool = False


def _member_count(member):
    kind, size = member.member_type, None
    if isinstance(kind, A.ArrayType):
        kind, size = kind.element_type, literal_int(kind.size)
        if size is None:
            return None
    if isinstance(kind, A.VectorType):
        text = f"vec{kind.size}" if kind.element_type.name == "float" else ""
    else:
        text = getattr(kind, "name", "")
    return distance_component_count(text, size)


def clip_distances(struct, builtin=_CLIP):
    """The :class:`ClipDistances` of ``struct``, or those of another ``builtin``, or ``None`` if it has none or one that no target can lay out."""
    found = []
    for member in struct.members:
        for attribute in member.attributes or []:
            parsed = distance_semantic(attribute.name)
            if parsed is not None and parsed[0] == builtin:
                found.append((parsed[1], member, _member_count(member)))
    if (
        not found
        or any(count is None for _index, _member, count in found)
        or len({index for index, _member, _count in found}) != len(found)
    ):
        return None
    found.sort(key=lambda entry: entry[0])
    elements = []
    for _index, member, (shape, count) in found:
        elements += [
            (member.name,) if shape == "scalar" else (member.name, element)
            for element in range(count)
        ]
    index, _member, (shape, _count) = found[0]
    return ClipDistances(
        frozenset(member.name for _index, member, _count in found),
        elements,
        plain=len(found) == 1 and index == 0 and shape != "vector",
        starts=index == 0,
        is_array=len(found) == 1 and index == 0 and shape == "array",
    )


class _ClipInterfaces(StageInterfaces):
    """Structures for the entry points that take or return clip distances in a form of Metal's own."""

    def __init__(self, program, separate):
        super().__init__(program, "metal")
        self.role = "output"
        self.read = self.are_read()
        # Without a fragment shader in the program, one in another file may read them.
        self.varyings = self.read or (
            separate and not _entries(program, frozenset({"fragment"}))
        )

    def are_read(self):
        """Whether a fragment shader of the program reads the clip distances."""
        entries = _entries(self.program, frozenset({"fragment"}))
        names = {
            name
            for function, _functions, structs in entries
            for parameter in function.parameters or []
            for struct in [structs.get(getattr(parameter.param_type, "name", None))]
            if struct is not None
            for found in [clip_distances(struct)]
            if found is not None
            for name in found.members
        }
        if any(
            _clip_parameters(function) for function, _functions, _structs in entries
        ):
            return True
        readers = {
            id(function): function
            for entry, functions, _structs in entries
            for function in [entry, *functions]
        }
        entry_points = {
            id(function)
            for function, _functions, _structs in _entries(self.program, _VERTEX_STAGES)
        }
        return any(
            isinstance(node, A.MemberAccessNode) and node.member in names
            for key, function in readers.items()
            if key not in entry_points
            for *_slot, node in slots(function.body)
        )

    def nested(self, type_node, structs):
        """The structure ``type_node`` names if its clip distances need another one in the current role."""
        struct = structs.get(getattr(type_node, "name", None))
        if struct is None or not isinstance(type_node, A.NamedType):
            return None
        found = clip_distances(struct)
        if found is None or (found.plain and not self.varyings):
            return None
        return struct

    def shared(self, type_node, structs):
        """The structure of a mesh shader's vertices that needs another one: that of its writes may fail."""
        struct = structs.get(getattr(type_node, "name", None))
        found = struct and clip_distances(struct)
        return struct if found and (self.read or not found.plain) else None

    def flat_struct(self, struct, structs):
        key = (struct.name, self.role)
        if key in self.flat:
            return self.flat[key]
        self.visited[id(struct)] = struct
        found = clip_distances(struct)
        kind = "Interface" if self.role == "output" else "FragmentInput"
        name = _unique(struct.name.removesuffix("Interface") + kind, self.used)
        members, places = [], []
        for member in struct.members:
            if member.name in found.members:
                continue
            members.append(clone(member))
            count = (
                literal_int(member.member_type.size)
                if isinstance(member.member_type, A.ArrayType)
                else None
            )
            places.append((member.name, (member.name,), count))
        taken = {member.name for member in struct.members}
        added, reached = clip_distance_members(
            found, taken, self.role == "output", self.varyings
        )
        members += added
        places += [(target, source, None) for target, source in reached]
        self._insert_after(struct, A.StructNode(name, members))
        self.flat[key] = (name, places)
        return self.flat[key]


def clip_distance_members(found, taken, clips, varyings, builtin=_CLIP):
    """The members that carry the clip distances ``found``, and ``(place in them, place in the declared structure)``.

    ``clips`` asks for the array that clips the primitive, and ``varyings`` for the fragment shader's values.
    """
    members, places = [], []
    if clips:
        name = _unique(f"{builtin[3].lower()}{builtin[4:]}s", taken)
        members.append(
            A.StructMemberNode(
                name,
                A.ArrayType(
                    A.PrimitiveType("float"),
                    A.LiteralNode(len(found.elements), A.PrimitiveType("int")),
                ),
                attributes=[A.AttributeNode(distance_semantic_spelling(builtin, 0))],
            )
        )
        places += [((name, k), place) for k, place in enumerate(found.elements)]
    if varyings:
        for index, place in enumerate(found.elements):
            name = _unique(f"clipDistance{index}", taken)
            members.append(
                A.StructMemberNode(
                    name,
                    A.PrimitiveType("float"),
                    attributes=[
                        A.AttributeNode("user", [A.IdentifierNode(f"clip{index}")])
                    ],
                )
            )
            places.append(((name,), place))
    return members, places


def _clip_parameters(function, builtin=_CLIP):
    return [
        parameter
        for parameter in function.parameters or []
        if any(
            (distance_semantic(a.name) or ("",))[0] == builtin
            for a in parameter.attributes or []
        )
    ]


def _separate_parameters(function, role, metal, varyings, builtin=_CLIP):
    """Give an entry point that takes or writes clip distances as parameters the ones that the target has."""
    parameters = _clip_parameters(function, builtin)
    if not parameters:
        return
    declared = A.StructNode(
        "",
        [
            A.StructMemberNode(p.name, p.param_type, attributes=p.attributes)
            for p in parameters
        ],
    )
    found = clip_distances(declared, builtin)
    # The GLSL generator itself reads the first elements into one input.
    taken_as_is = found and (
        (found.plain and not varyings)
        if metal
        else (
            found.is_array
            or (role == "input" and found.starts and len(parameters) == 1)
        )
    )
    if found is None or taken_as_is:
        return
    taken = _declared_names(function)
    members, places = clip_distance_members(
        found, taken, role == "output" or not metal, varyings, builtin
    )
    index = function.parameters.index(parameters[0])
    function.parameters = [p for p in function.parameters if p not in parameters]
    function.parameters[index:index] = [
        A.ParameterNode(
            member.name,
            member.member_type,
            attributes=member.attributes,
            qualifiers=["out"] if role == "output" else [],
        )
        for member in members
    ]
    copies = [(_place(target), _place(source)) for target, source in places]
    body = function.body
    locals_ = [A.VariableNode(p.name, clone(p.param_type)) for p in parameters]
    if role == "input":
        body.statements[:0] = [
            *locals_,
            *(assign(value, given) for given, value in copies),
        ]
        return
    body.statements[:0] = locals_
    written = [assign(given, value) for given, value in copies]
    replace_returns(body, lambda node: [*map(clone, written), node])
    if not isinstance(body.statements[-1], A.ReturnNode):
        body.statements += written


def _place(place):
    return member_place(place[0], place[1:])


def keep_clip_link(code, program, source):
    """Keep an imported vertex stage linkable when the user saves the intermediate CrossGL.

    Metal has no fragment clip distance input. Its output needs no extra user attributes
    when saved, even if it declares the very same clip array as a GLSL vertex shader.
    """
    if (
        source == "metal"
        or _CLIP not in code
        or _entries(program, frozenset({"fragment"}))
    ):
        return code
    for function, _functions, structs in _entries(program, _VERTEX_STAGES):
        returned = structs.get(getattr(function.return_type, "name", None))
        if _clip_parameters(function) or (returned and clip_distances(returned)):
            return f"#pragma {_CLIP_LINK}\n{code}"
    return code


def _take_clip_link(program):
    """Consume the link request on every target so it never reaches a native compiler."""
    lines = getattr(program, "preprocessors", None)
    if not lines:
        return False
    kept = [
        line
        for line in lines
        if not (
            getattr(line, "directive", None) == "pragma"
            and str(getattr(line, "content", "")).strip() == _CLIP_LINK
        )
    ]
    if len(kept) == len(lines):
        return False
    program.preprocessors = kept
    return True


def carry_clip_distances(program, source, target) -> None:
    """Give the stages of ``program`` clip distances that Metal takes, unless ``source`` is Metal.

    GLSL has the arrays ``gl_ClipDistance`` and ``gl_CullDistance``, which take the place of HLSL's parameters.
    """
    if not isinstance(program, A.ShaderNode):
        return
    separate = _take_clip_link(program) or source not in {"cgl", "crossgl"}
    if target in _GLSL_TARGETS:
        for stage, role in _ROLES.items():
            for function, *_rest in _entries(program, frozenset({stage})):
                for builtin in (_CLIP, "gl_CullDistance") if function.body else ():
                    _separate_parameters(function, role, False, False, builtin)
        return
    if target != "metal" or source == "metal":
        return
    entries = _entries(program, _VERTEX_STAGES | {"fragment"})
    if not any(
        distance_semantic(attribute.name)
        for struct in _structs(program)
        for member in struct.members
        for attribute in member.attributes or []
    ) and not any(_clip_parameters(function) for function, *_rest in entries):
        return
    interfaces = _ClipInterfaces(program, separate)
    for stage, role in _ROLES.items():
        interfaces.role = role
        for function, _functions, structs in _entries(program, frozenset({stage})):
            if function.body is not None:
                interfaces.flatten(function, structs, parameters=role == "input")
                _separate_parameters(function, role, True, interfaces.varyings)
    interfaces.role = "output"
    for stage in stages(program):
        if normalize_stage_name(getattr(stage, "stage", None)) == "mesh":
            interfaces.separate_mesh_outputs(stage)
    interfaces.release_members()


def fragment_takes_clip_distances(program):
    """Whether a mesh or vertex function of ``program``, whose fragment shaders have their form, writes varyings."""
    entries = _entries(program, frozenset({"fragment"}))
    members = [
        member
        for function, _functions, structs in entries
        for parameter in function.parameters or []
        for struct in [structs.get(getattr(parameter.param_type, "name", None))]
        for member in [parameter, *(struct.members if struct is not None else [])]
    ]
    return not entries or any(
        attribute.name == "user"
        and any(getattr(a, "name", None) == "clip0" for a in attribute.arguments or [])
        for member in members
        for attribute in member.attributes or []
    )


def _structs(program):
    owners = [program, *stages(program)]
    return [
        struct
        for owner in owners
        for name in ("structs", "local_structs")
        for struct in getattr(owner, name, None) or []
        if isinstance(struct, A.StructNode)
    ]
