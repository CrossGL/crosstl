"""Vertex and fragment interfaces whose structure contains another structure, for targets that take no such nesting.

HLSL and Slang collect the semantics of a stage interface through any depth of structures::

    struct Attr { float2 uv : TEXCOORD0; };
    struct VsOut { Attr a; float4 pos : SV_Position; };

A WGSL entry point structure holds scalars and vectors, and in a Metal ``[[stage_in]]`` structure, a GLSL location or a
SPIR-V one a structure's members have no semantics of their own. For those targets :func:`flatten_nested_stage_interfaces` gives
each vertex and fragment entry point a structure with one member per innermost member (``VsOutInterface { uv; pos; }``).
An input is copied into the declared structure at the start of the body, and an output out of it at every ``return``,
so the rest of the program is unchanged. The geometry and tessellation shaders between them take the same structures in
their primitives, patches and streams (:mod:`.vertex_array_structures`).

A structure that is both a vertex shader's input and an input or output between stages gets a second structure too on
GLSL and Metal: a vertex attribute and a varying are declared differently there. The other targets need one when the
structure holds the position, which is a built-in between the stages and an attribute before them.

A semantic on the outer member numbers the inner ones in order, as in HLSL: ``Attr a : TEXCOORD2`` puts the first
member at ``TEXCOORD2`` and the next at ``TEXCOORD3``. An interpolation modifier there applies to each of them. An outer
``@location`` gives a matrix or an array as many locations as it takes, and a member's own ``@location`` restarts the
count, as in a GLSL interface block. In an array of structures without a semantic of its own, each element takes the
semantic indices after those of the element before it, as DXC assigns them. An array whose structure has explicit
locations, built-ins or another such array, and an outer HLSL semantic over a matrix or an array, are refused. The GLSL, Metal and SPIR-V generators number the members of a structure under ``@location`` and of an interface
block themselves, so there such a structure stays.

Metal and WGSL give a vector its own location, and their generators split a matrix or an array of vectors that far. A
member of more dimensions (``vec2 t[2][3]``, ``mat3 m[2]``) becomes one member per array of vectors or matrix here.
"""

from __future__ import annotations

import re
from functools import cached_property

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from ..stage_utils import normalize_stage_name
from .argument_buffer_data import _type_names
from .builtin_input_reads import pass_copied_inputs
from .composite_varyings import composite_parts, structures_used_whole
from .compute_entry_values import _unique
from .hub_types import call_name, iter_structs, type_from_node
from .rewrite import child_slots, clone, get_child, set_child
from .stage_varyings import (
    attribute_text,
    explicit_location,
    literal_int,
    location_span,
    stages,
)
from .stored_stage_structures import (
    mesh_output_parameters,
    separate_mesh_outputs,
    stored_structures,
)
from .vertex_array_structures import (
    separate_array_structures,
    separate_stream_structures,
)
from .written_stage_inputs import (
    _declared_names,
    _entries,
    _function_stage,
    _global_names,
    _walk,
)

__all__ = [
    "NestedStageInterfaceError",
    "StageInterfaces",
    "assign",
    "copies_of",
    "flatten_nested_stage_interfaces",
    "interface_type_names",
    "insert_struct_after",
    "member_place",
    "replace_returns",
    "split_member",
    "stage_interfaces",
]

# Targets that read semantics through nested structures themselves, and CrossGL, which carries them.
_NESTING_TARGETS = frozenset(
    {
        "cgl",
        "crossgl",
        "directx",
        "hlsl",
        "dx11",
        "dx12",
        "d3d11",
        "d3d12",
        "slang",
    }
)
# Targets that declare a vertex attribute and a varying of the same structure differently.
_ROLE_TARGETS = frozenset({"opengl", "glsl", "webgl", "gles", "essl", "metal"})
# Targets whose generators number the members of a structure from the ``@location`` of the member that holds it.
_LOCATED_TARGETS = (_ROLE_TARGETS - {"metal"}) | {"vulkan", "spirv", "spir-v"}
# Targets whose generators split a matrix or an array of vectors into its vectors, and nothing larger.
_VECTOR_TARGETS = frozenset({"metal", "wgsl", "webgpu"})
_STAGES = frozenset({"vertex", "fragment"})
_OUTPUT_QUALIFIERS = frozenset({"out", "inout"})
_MODIFIERS = frozenset(
    {
        "flat",
        "nointerpolation",
        "linear",
        "smooth",
        "noperspective",
        "centroid",
        "sample",
        "precise",
        "invariant",
        "perprimitive",
    }
)


class NestedStageInterfaceError(TranslationDiagnostic):
    """A stage interface with a nested structure whose members have no single location each."""

    code = f"{CODE_PREFIX}nested-stage-interface-unsupported"


def flatten_nested_stage_interfaces(program, target, apart=frozenset()) -> None:
    """Give the entry points of ``program`` between its vertex and fragment stage structures without nested ones.

    Those in ``apart`` get a member for each element of an array and each column of a matrix, too.
    """
    target = str(target or "").lower()
    if target in _NESTING_TARGETS - {"slang"} or not isinstance(program, A.ShaderNode):
        return
    interfaces = StageInterfaces(program, target, apart)
    for function, _functions, structs in _entries(program):
        if interfaces.stage_of(function) in _STAGES and function.body is not None:
            interfaces.flatten(function, structs)
    for stage in ("geometry", "tessellation_control", "tessellation_evaluation"):
        for function, functions, structs in _entries(program, frozenset({stage})):
            if function.body is not None:
                interfaces.flatten_vertex_arrays(stage, function, functions, structs)
    if interfaces.stored:
        for stage in stages(program):
            if normalize_stage_name(getattr(stage, "stage", None)) == "mesh":
                interfaces.separate_mesh_outputs(stage)
    interfaces.finish()


def interface_type_names(program, without=frozenset()):
    """The names of the types that the entry points of ``program`` take and return, but for the stages ``without``."""
    entries = [
        (getattr(stage, "entry_point", None), getattr(stage, "stage", None))
        for stage in stages(program)
    ]
    entries += [
        (function, _function_stage(function))
        for function in getattr(program, "functions", None) or []
        if isinstance(function, A.FunctionNode) and _function_stage(function)
    ]
    # A mesh, hull, domain or geometry entry point takes its structures in arrays, patches and streams.
    return {
        name
        for function, stage in entries
        if isinstance(function, A.FunctionNode)
        and normalize_stage_name(stage) not in without
        for kind in [
            function.return_type,
            *(parameter.param_type for parameter in function.parameters or []),
        ]
        for name in _type_names(kind)
    }


def _refuse(place, reason, target):
    raise NestedStageInterfaceError(
        f"the stage interface member {_spelled(place)} {reason}, which takes more than one location; declare its "
        "members in the interface structure itself",
        target=target,
    )


def _splits(member, target):
    """Whether ``target`` takes only the elements of the array ``member``: arrays of vectors, or matrices."""
    kind = member.member_type
    return (
        target in _VECTOR_TARGETS
        and isinstance(kind, A.ArrayType)
        and isinstance(kind.element_type, (A.ArrayType, A.MatrixType))
        and "imageblock_data" not in _names(member)
    )


def split_member(place, member, attributes, target):
    """``(place, member, attributes)`` for each part of a member without a structure that ``target`` takes.

    That is the member itself, or each array of vectors and each matrix in an array of them.
    """
    if not _splits(member, target):
        return [(place, member, attributes)]
    count = _element_count(member.member_type)
    element_type = member.member_type.element_type
    if count is None:
        _refuse(place, "is an array without a constant size", target)
    found = []
    for index in range(count):
        element = clone(member)
        element.member_type = clone(element_type)
        moved = [clone(attribute) for attribute in attributes]
        for attribute in filter(_is_semantic, moved):
            _move(place, attribute, index * location_span(element_type), target)
        found += split_member((*place, index), element, moved, target)
    return found


def _move(place, attribute, distance, target):
    """Move the semantic ``attribute`` of the member at ``place`` up by ``distance`` locations."""
    name = str(attribute.name)
    if name.lower() == "location":
        first = literal_int(attribute.arguments[0])
        if first is None:
            _refuse(place, "has no constant location", target)
        attribute.arguments = [A.LiteralNode(first + distance, A.PrimitiveType("int"))]
        return
    if name.lower().startswith(("gl_", "sv_")):
        _refuse(place, "is an array of arrays or matrices", target)
    base, index = re.fullmatch(r"(.*?)(\d*)", name).groups()
    attribute.name = f"{base}{int(index or 0) + distance}"


def insert_struct_after(program, struct, other):
    """Declare a companion structure in the scope of the original, including stage-local types."""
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


def stage_interfaces(program, target):
    """What gives the structures of ``program`` their flat forms."""
    return StageInterfaces(program, target)


def _stage_lookup(program):
    """Index the first explicit stage of each entry for the duration of this pass."""
    by_entry = {}
    for stage in stages(program):
        by_entry.setdefault(id(getattr(stage, "entry_point", None)), stage)

    def stage_of(function):
        stage = by_entry.get(id(function))
        if stage is None:
            return _function_stage(function)
        return normalize_stage_name(getattr(stage, "stage", None))

    return stage_of


def _names(node):
    names = {str(name).lower() for name in getattr(node, "qualifiers", None) or []}
    return names | {
        str(attribute.name).lower()
        for attribute in getattr(node, "attributes", None) or []
    }


class StageInterfaces:
    """The structures that the entry points of a program take and return in place of the declared ones."""

    def __init__(self, program, target, apart=frozenset()):
        self.program = program
        self.target = target
        self.used = _global_names(program)
        self.flat = (
            {}
        )  # Structure name -> (flat structure name, [(flat member name, path, array elements)])
        self.visited = {}
        # The inputs that became locals: (entry point, name, type).
        self.copied = []
        self.stage_of = _stage_lookup(program)
        # Structures whose members Metal output declares for a buffer, so no stage can take them.
        self.stored = stored_structures(program) if target == "metal" else frozenset()
        self.vertex_inputs = {
            getattr(parameter.param_type, "name", None)
            for function, _functions, structs in _entries(program)
            if self.stage_of(function) == "vertex"
            for parameter in function.parameters or []
            if not _names(parameter) & _OUTPUT_QUALIFIERS
            and getattr(parameter.param_type, "name", None) in structs
        }
        # Structures with matrices or arrays that the entry points alone exchange in parts.
        self.split = (
            self._split_structures()
            if target == "metal"
            else apart - self.vertex_inputs
        )

    def _split_structures(self):
        varyings, structures = set(), {}
        for function, _functions, structs in _entries(self.program):
            if self.stage_of(function) not in _STAGES:
                continue
            types = [function.return_type]
            for parameter in function.parameters or []:
                types.append(parameter.param_type)
            for kind in types:
                name = getattr(kind, "name", None)
                if name in structs:
                    structures[name] = structs[name]
                    if kind is types[0] or self.stage_of(function) == "fragment":
                        varyings.add(name)
        both = varyings & self.vertex_inputs
        return structures_used_whole(
            self.program,
            [struct for name, struct in structures.items() if name not in both],
        )

    @cached_property
    def called(self):
        """The functions that something in the program calls. Entry points share most of theirs: each is read once."""
        functions = {
            id(candidate): candidate
            for function, functions, _structs in _entries(self.program)
            for candidate in [function, *functions]
        }
        return {
            call_name(node)
            for function in functions.values()
            for node in _walk(function.body)
            if isinstance(node, A.FunctionCallNode)
        }

    # Structures --------------------------------------------------------------

    def inner(self, member, structs):
        """The structure to flatten that ``member`` holds, or ``None``, and whether it holds an array of them."""
        kind, is_array = member.member_type, False
        while isinstance(kind, A.ArrayType):
            kind, is_array = kind.element_type, True
        struct = structs.get(getattr(kind, "name", None))
        if "imageblock_data" in _names(member):
            # Metal tile memory, which is not part of what passes between the stages.
            struct = None
        elif self.target in _LOCATED_TARGETS and (
            "location" in _names(member) or "glsl_interface_block" in _names(struct)
        ):
            struct = None
        return struct, is_array

    def nested(self, type_node, structs):
        """The structure ``type_node`` names if it contains a structure that the target cannot take there."""
        struct = structs.get(getattr(type_node, "name", None))
        if struct is None or not isinstance(type_node, A.NamedType):
            return None
        if struct.name in self.split:
            return struct
        if self.target in _NESTING_TARGETS:
            return None
        return (
            struct
            if any(
                self.inner(m, structs)[0] or _splits(m, self.target)
                for m in struct.members
            )
            else None
        )

    def shared(self, type_node, structs):
        """The structure ``type_node`` names if a vertex shader takes it as its input too.

        GLSL and Metal declare the two roles of a member differently: an attribute, and a varying that both stages name.
        On every target a position is an attribute in the first role and the position built-in in the second.
        For Metal, a structure that a buffer holds needs a second one too (:mod:`.stored_stage_structures`).
        """
        name = getattr(type_node, "name", None)
        if name in self.stored and isinstance(type_node, A.NamedType):
            return structs.get(name)
        if name not in self.vertex_inputs or not isinstance(type_node, A.NamedType):
            return None
        struct = structs.get(name)
        if self.target in _ROLE_TARGETS or (
            struct is not None
            and any("gl_position" in _names(member) for member in struct.members)
        ):
            return struct
        return None

    def leaves(
        self, struct, structs, path=(), modifiers=(), semantic=None, element=None
    ):
        """``(path, member, attributes)`` for each innermost member of ``struct``, the ``element``-th of an array."""
        self.visited[id(struct)] = struct
        found = []
        for member in struct.members:
            inner, is_array = self.inner(member, structs)
            place = (*path, member.name)
            own = list(member.attributes or [])
            if inner is None:
                if semantic is not None:
                    if not semantic.takes(member.member_type):
                        self.refuse(place, "is not a scalar or a vector")
                    own = [a for a in own if not _is_semantic(a)] + [
                        semantic.take(member)
                    ]
                elif element is not None:
                    own = self.element_attributes(place, member, element)
                held = {str(attribute.name).lower() for attribute in own}
                own += [clone(m) for m in modifiers if m.name.lower() not in held]
                parts = None
                if "imageblock_data" not in _names(member) and (
                    self.target == "metal" or struct.name in self.split
                ):
                    parts = composite_parts(member, own)
                if parts is None:
                    found += split_member(place, member, own, self.target)
                else:
                    found += [
                        ((*place, *index), part, part.attributes)
                        for index, part in parts
                    ]
                continue
            outer = next((a for a in own if _is_semantic(a)), None)
            if outer is None and "glsl_interface_block" in _names(inner):
                # A member of the block without a location follows the one before.
                outer = A.AttributeNode("location", [A.LiteralNode(0, None)])
            numbered = semantic or (outer and _Numbered(outer))
            count = _element_count(member.member_type) if is_array else None
            if is_array and (
                count is None
                or isinstance(member.member_type.element_type, A.ArrayType)
                or element is not None
                or numbered is not None
            ):
                self.refuse(place, "is an array of structures")
            for index in [None] if count is None else range(count):
                found += self.leaves(
                    inner,
                    structs,
                    place if index is None else (*place, index),
                    (*(a for a in own if a.name.lower() in _MODIFIERS), *modifiers),
                    numbered,
                    element if index is None else index,
                )
        return found

    def element_attributes(self, place, member, element):
        """The attributes of ``member`` in element ``element`` of an array, with the semantic index moved up."""
        attributes = [clone(attribute) for attribute in member.attributes or []]
        for attribute in filter(_is_semantic, attributes):
            name = str(attribute.name)
            if name.lower().startswith(("gl_", "sv_")) or name.lower() == "location":
                self.refuse(place, "is in an array of structures")
            _move(
                place,
                attribute,
                element * location_span(member.member_type),
                self.target,
            )
        return attributes

    def refuse(self, place, reason):
        _refuse(place, reason, self.target)

    def refuse_repeated_semantics(self, leaves):
        """Two members of one interface with the same semantic would overwrite each other."""
        first = {}
        for place, _member, attributes in leaves:
            for attribute in filter(_is_semantic, attributes):
                values = [getattr(a, "value", a) for a in attribute.arguments or []]
                key = (str(attribute.name).lower(), str(values))
                if key in first:
                    raise NestedStageInterfaceError(
                        f"the stage interface members {_spelled(first[key])} and {_spelled(place)} have the same "
                        f"semantic {attribute.name}; give each its own",
                        target=self.target,
                    )
                first[key] = place

    def flat_struct(self, struct, structs):
        if struct.name in self.flat:
            return self.flat[struct.name]
        name = _unique(f"{struct.name}Interface", self.used)
        taken, members, places = set(), [], []
        leaves = self.leaves(struct, structs)
        self.refuse_repeated_semantics(leaves)
        last = [member.name for _place, member, _attributes in leaves]
        for place, member, attributes in leaves:
            short = last.count(member.name) == 1
            flat_name = _unique(member.name if short else _joined(place), taken)
            copied = clone(member)
            copied.name = flat_name
            copied.attributes = [clone(attribute) for attribute in attributes]
            copied.default_value = None
            members.append(copied)
            places.append((flat_name, place, _element_count(member.member_type)))
        self._insert_after(struct, A.StructNode(name, members))
        self.flat[struct.name] = (name, places)
        return self.flat[struct.name]

    def _insert_after(self, struct, flat):
        insert_struct_after(self.program, struct, flat)

    def finish(self):
        """Hand the inputs that became locals to the helpers that read them, and release the flattened structures."""
        pass_copied_inputs(self.program, self.target, self.copied)
        self.release_members()

    def release_members(self):
        """Remove the semantics of the structures that were flattened, where no entry point takes them any more."""
        if not self.visited:
            return
        taken = interface_type_names(self.program)
        # An entry point that keeps a nested structure reads the semantics in the inner ones.
        structs = {struct.name: struct for struct in iter_structs(self.program)}
        found = list(taken)
        while found:
            struct = structs.get(found.pop())
            for member in getattr(struct, "members", None) or []:
                inner = set(_type_names(member.member_type)) - taken
                taken |= inner
                found += inner
        for struct in self.visited.values():
            if struct.name not in taken:
                for member in struct.members:
                    member.attributes = []

    def separate_mesh_outputs(self, stage):
        """Give a mesh shader's vertices and primitives structures of their own where a buffer holds the declared one."""
        structs = {
            struct.name: struct
            for holder in (self.program.structs, getattr(stage, "local_structs", None))
            for struct in holder or []
            if isinstance(struct, A.StructNode)
        }
        entry = stage.entry_point
        for parameter in mesh_output_parameters(entry):
            struct = self.shared(parameter.param_type.element_type, structs)
            if struct is None:
                continue
            names = self.used | _declared_names(entry)
            flat, places = self.flat_struct(struct, structs)
            use = separate_mesh_outputs(
                entry,
                parameter,
                flat,
                places,
                lambda preferred, names=names: _unique(preferred, names),
                copies_of,
            )
            if use is not None:
                self.refuse(
                    (parameter.name,),
                    f"is an array of '{struct.name}', which a buffer holds too, and is used other than by an "
                    "assignment to an element or its member",
                )

    # Entry points ------------------------------------------------------------

    def flatten_vertex_arrays(self, stage, entry, functions, structs):
        """Give the vertices that a geometry, hull or domain shader takes and writes structures without nested ones."""

        def change(separate, function):
            used = self.used | _declared_names(function)
            separate(
                function, structs, self, lambda name: _unique(name, used), copies_of
            )

        if stage == "geometry":
            for function in [entry, *functions]:
                if function.body is not None:
                    change(separate_stream_structures, function)
        if self.target == "metal":
            # The host fills a buffer with the vertices, so they keep the declared structure. A tessellated vertex
            # function reads its patch in a form of its own, but returns an ordinary structure.
            if stage == "tessellation_evaluation":
                self.flatten(entry, structs, parameters=False)
            return
        named = {
            attribute_text(argument)
            for attribute in entry.attributes or []
            if str(attribute.name).lower() == "patchconstantfunc"
            for argument in attribute.arguments or []
        }
        for function in [entry, *(f for f in functions if f.name in named)]:
            if function.body is not None:
                change(separate_array_structures, function)
                if stage != "geometry":
                    self.flatten(function, structs)

    def only_reads_members(self, function, parameter, structs):
        """Whether ``parameter`` is an input of a structure without nesting that is only used through its members."""
        if self.nested(parameter.param_type, structs) or (
            _names(parameter) & _OUTPUT_QUALIFIERS
        ):
            return False
        uses = members = 0
        for node in _walk(function.body):
            if isinstance(node, A.IdentifierNode) and node.name == parameter.name:
                uses += 1
            if isinstance(node, A.MemberAccessNode) and (
                isinstance(node.object_expr, A.IdentifierNode)
                and node.object_expr.name == parameter.name
            ):
                members += 1
        return uses == members

    def flatten(self, function, structs, parameters=True):
        returned = self.nested(function.return_type, structs) or self.shared(
            function.return_type, structs
        )
        vertex = self.stage_of(function) == "vertex"
        parameters = [
            (parameter, struct)
            for parameter in (function.parameters or [] if parameters else [])
            if "imageblock_data" not in _names(parameter)
            and (
                struct := self.nested(parameter.param_type, structs)
                or (
                    None
                    if vertex
                    and not _names(parameter) & _OUTPUT_QUALIFIERS
                    and getattr(parameter.param_type, "name", None) not in self.stored
                    else self.shared(parameter.param_type, structs)
                )
            )
        ]
        if (returned is None and not parameters) or function.name in self.called:
            return
        locals_used = self.used | _declared_names(function)
        before, after = [], []
        for parameter, struct in parameters:
            name, declared = parameter.name, parameter.param_type
            qualifiers = _names(parameter)
            index = function.parameters.index(parameter)
            replacements = []
            if self.only_reads_members(function, parameter, structs):
                # The members of the second structure have the same names.
                parameter.param_type = A.NamedType(self.flat_struct(struct, structs)[0])
                continue
            before.append(A.VariableNode(name, declared))
            if "out" not in qualifiers:
                flat, places = self.flat_struct(struct, structs)
                parameter.name = _unique(f"{name}_interface", locals_used)
                parameter.param_type = A.NamedType(flat)
                parameter.qualifiers = [
                    q for q in parameter.qualifiers if str(q).lower() != "inout"
                ]
                replacements.append(parameter)
                self.copied.append((function, name, declared))
                before += copies_of(name, parameter.name, places, inward=True)
            if qualifiers & _OUTPUT_QUALIFIERS:
                # One output parameter per member, the form every generator takes.
                for place, member, attributes in self.leaves(struct, structs):
                    output = _unique(_joined((name, *place)), locals_used)
                    replacements.append(
                        A.ParameterNode(
                            output,
                            clone(member.member_type),
                            attributes=[clone(attribute) for attribute in attributes],
                            qualifiers=["out"],
                        )
                    )
                    after.append(
                        assign(A.IdentifierNode(output), member_place(name, place))
                    )
            function.parameters[index : index + 1] = replacements
        body = function.body
        if returned is not None:
            flat, places = self.flat_struct(returned, structs)
            value = _unique("stage_value", locals_used)
            output = _unique("stage_output", locals_used)
            declared = function.return_type
            function.return_type = A.NamedType(flat)

            def leave(node):
                source, statements = value, []
                if isinstance(node.value, A.IdentifierNode):
                    source = node.value.name
                else:
                    statements.append(
                        A.VariableNode(value, clone(declared), node.value)
                    )
                statements.append(A.VariableNode(output, A.NamedType(flat)))
                statements += copies_of(source, output, places, inward=False)
                statements += [clone(statement) for statement in after]
                statements.append(A.ReturnNode(A.IdentifierNode(output)))
                return statements

            replace_returns(body, leave)
        elif after:
            replace_returns(
                body, lambda node: [*(clone(statement) for statement in after), node]
            )
            if not isinstance((body.statements or [None])[-1], A.ReturnNode):
                body.statements += [clone(statement) for statement in after]
        body.statements[:0] = before


class _Numbered:
    """The consecutive semantics that one on a structure gives its members."""

    def __init__(self, attribute):
        self.attribute = attribute
        self.is_location = attribute.name.lower() == "location"
        if self.is_location:
            self.base, first = "", attribute.arguments[0].value
        else:
            self.base, first = re.fullmatch(r"(.*?)(\d*)", attribute.name).groups()
        self.next = int(first or 0)

    def takes(self, member_type):
        """Whether the number of locations a value of ``member_type`` takes is known."""
        if self.is_location:
            while isinstance(member_type, A.ArrayType):
                member_type = member_type.element_type
            if isinstance(member_type, A.MatrixType):
                return True
        return type_from_node(member_type) is not None

    def take(self, member):
        attribute = clone(self.attribute)
        if not self.is_location:
            attribute.name = f"{self.base}{self.next}"
            self.next += 1
            return attribute
        own = explicit_location(member)
        location = self.next if own is None else own
        attribute.arguments = [A.LiteralNode(location, A.PrimitiveType("int"))]
        self.next = location + location_span(member.member_type)
        return attribute


def _is_semantic(attribute):
    name = str(attribute.name).lower()
    if name == "location":
        return len(attribute.arguments or []) == 1 and isinstance(
            attribute.arguments[0], A.LiteralNode
        )
    return not attribute.arguments and name not in _MODIFIERS


def member_place(local, place):
    value = A.IdentifierNode(local)
    for step in place:
        value = (
            A.ArrayAccessNode(value, A.LiteralNode(step, A.PrimitiveType("int")))
            if isinstance(step, int)
            else A.MemberAccessNode(value, step)
        )
    return value


def _joined(place):
    return "_".join(map(str, place))


def _spelled(place):
    return ".".join(map(str, place))


def assign(target, value):
    return A.ExpressionStatementNode(A.AssignmentNode(target, value))


def _element_count(member_type):
    """The number of elements of an array, or ``None``."""
    if isinstance(member_type, A.ArrayType):
        return literal_int(member_type.size)
    return None


def copies_of(local, interface, places, inward=False):
    """The statements that copy the value ``local`` to its flat form ``interface``, or back when ``inward``."""
    statements = []
    for flat_name, place, count in places:
        # An array varying becomes one member per element on targets that take no array there.
        for index in [None] if count is None else range(count):
            path = flat_name if isinstance(flat_name, tuple) else (flat_name,)
            flat, nested = member_place(interface, path), member_place(local, place)
            if index is not None:
                flat, nested = (
                    A.ArrayAccessNode(
                        value, A.LiteralNode(index, A.PrimitiveType("int"))
                    )
                    for value in (flat, nested)
                )
            statements.append(assign(nested, flat) if inward else assign(flat, nested))
    return statements


def replace_returns(node, leave):
    """Replace every ``return`` below ``node`` by the statements ``leave`` makes of it."""
    if isinstance(node, A.LambdaNode):
        return
    statements = getattr(node, "statements", None)
    if isinstance(statements, list):
        for index in range(len(statements) - 1, -1, -1):
            if isinstance(statements[index], A.ReturnNode):
                statements[index : index + 1] = leave(statements[index])
            else:
                replace_returns(statements[index], leave)
        return
    for field, key in list(child_slots(node)):
        child = get_child(node, field, key)
        if isinstance(child, A.ReturnNode):
            set_child(node, field, key, A.BlockNode(leave(child)))
        else:
            replace_returns(child, leave)
