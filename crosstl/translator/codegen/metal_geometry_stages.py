"""Geometry shaders written as Metal mesh functions.

Metal has no geometry stage, but a mesh function can do its work: one mesh threadgroup, of one thread, runs the shader
once for one input primitive. The host puts the vertex stage's outputs in a buffer, ``<entry>_input_points``, the
vertices of a primitive in a row, and draws one threadgroup for each run::

    drawMeshThreadgroups(MTLSize(instances of the shader, input primitives, drawn instances), ...)

``threadgroup_position_in_grid`` then tells the instance of the shader (``SV_GSInstanceID``, ``gl_InvocationID``) in
``x`` and the primitive (``SV_PrimitiveID``, ``gl_PrimitiveIDIn``) in ``y``.

:func:`lower_metal_geometry` writes the mesh stage as CrossGL, from the form that takes its primitive as a parameter
and appends vertices to a stream object. HLSL's shaders have it, and :mod:`..semantics.hlsl_geometry_streams` gives it
to GLSL's. The entry's body becomes a function of its own, so that it may return early. ``Append`` stores the vertex
and its place in the strip::

    void geometry_main_append(inout geometry_main_Strip strip, GSOutput value) {
        if (strip.count < 6u) {
            strip.vertices[strip.count] = value;
            strip.places[strip.count] = strip.length;
            ...

and the mesh entry writes the stored vertices, and a primitive for each one that completes it. The triangle at place
``p`` of a strip has the vertices ``p``, ``p + 1`` and ``p + 2``, the last two swapped for an odd ``p``, which keeps
the winding order and the first vertex, the one that ``flat`` values come from in all three languages.

The members that select a layer or a viewport or that number the primitive belong to a primitive in Metal, so the
primitive takes them from its first vertex. A point has the size that the shader gives it, else 1.

A shader that appends more vertices than a mesh holds (256) or to several streams is refused, and so is a stream
function that two geometry entries call.
"""

from __future__ import annotations

from copy import deepcopy

from ..ast import (
    ArrayType,
    AssignmentNode,
    AttributeNode,
    ExpressionStatementNode,
    FunctionCallNode,
    FunctionNode,
    IdentifierNode,
    LiteralNode,
    MemberAccessNode,
    NamedType,
    ParameterNode,
    PointerType,
    PrimitiveType,
    ShaderStage,
    StageMap,
    StructMemberNode,
    StructNode,
    VariableNode,
)
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from ..semantics.compound_values import identifier_names
from ..semantics.geometry_streams import GeometryEntry, stream_method
from ..semantics.hlsl_geometry_streams import raise_geometry_streams_for_metal
from ..semantics.hub_types import call_name
from ..semantics.metal_clip_distances import (
    clip_distance_members,
    clip_distances,
    fragment_takes_clip_distances,
)
from ..semantics.nested_stage_interfaces import split_member
from ..semantics.rewrite import set_child
from ..semantics.stage_varyings import INTERPOLATION, replace_statement, slots
from ..stage_utils import normalize_stage_name
from .metal_post_tessellation import _interface_struct_names

__all__ = ["MetalGeometryError", "lower_metal_geometry"]

_STAGE = "geometry"
# The most vertices that one mesh holds (MSL 4.1 section 2.20.1).
_MAX_VERTICES = 256
_TOPOLOGIES = {
    "PointStream": "point",
    "LineStream": "line",
    "TriangleStream": "triangle",
}
# The index type of a primitive, and how many vertices of its strip precede the one that completes it.
_PRIMITIVES = {"point": ("uint", 0), "line": ("uvec2", 1), "triangle": ("uvec3", 2)}
_PRIMITIVE_ATTRIBUTES = frozenset(
    {"render_target_array_index", "viewport_array_index", "primitive_id"}
)
# The entry's attributes that say nothing Metal needs.
_ENTRY_ATTRIBUTES = frozenset({"stage_entry", "shader"})
# The entry whose stream a function takes.
_STREAM_OF = "metal_geometry_stream_of"
_VIEW = "gl_ViewIndex"
# The built-in inputs of a run, and the semantic that an entry parameter carries each with.
_INPUT_SEMANTICS = {
    "gl_InvocationID": "gl_InvocationID",
    "gl_PrimitiveIDIn": "gl_PrimitiveID",
    _VIEW: _VIEW,
}
# Where the mesh entry finds them.
_RUN_INPUTS = {
    "gl_InvocationID": "{group}.x",
    "gl_PrimitiveIDIn": "{group}.y",
    _VIEW: "{view}",
}

_SUPPORT = """
shader geometry {{
    struct {strip} {{
        {vertex} vertices[{size}];
        {strip_members}
        uint count;
    }}
    void {append}(inout {strip} strip, {vertex} value) {{
        if (strip.count < {size}u) {{
            strip.vertices[strip.count] = value;
            {place}
            strip.count++;
        }}
    }}
    mesh {{
        @outputtopology("{topology}")
        @numthreads(1, 1, 1)
        void {entry}({parameters}) {{
            {point} {points}[{corners}];
            for (uint corner = 0u; corner < {corners}u; ++corner) {{
                {points}[corner] = {buffer}[({group}.z * {groups}.y + {group}.y) * {corners}u + corner];
            }}
            {strip} {state};
            {start}
            {invocation}({arguments});
            {finish}
        }}
    }}
}}
"""
_POINTS = """
SetMeshOutputCounts({state}.count, {state}.count);
for (uint {last} = 0u; {last} < {state}.count; ++{last}) {{
    {write_vertex}
    {indices}[{last}] = {last};
    {write_primitive}
}}
"""
_STRIPS = """
SetMeshOutputCounts({state}.count, {state}.primitives);
uint {made} = 0u;
for (uint {last} = 0u; {last} < {state}.count; ++{last}) {{
    {write_vertex}
    if ({state}.places[{last}] >= {before}u) {{
        uint {first} = {last} - {before}u;
        {write_corners}
        {write_primitive}
        ++{made};
    }}
}}
"""
_PLACE = """
strip.places[strip.count] = strip.length;
if (strip.length >= {before}u) {{
    strip.primitives++;
}}
strip.length++;
"""
_CORNERS = {
    "line": "{indices}[{made}] = uvec2({first}, {last});",
    "triangle": (
        "uint odd = {state}.places[{last}] & 1u;\n"
        "uvec3 corners = uvec3({first}, {first} + 1u + odd, {first} + 2u - odd);\n"
        "{indices}[{made}] = corners;"
    ),
}


class MetalGeometryError(TranslationDiagnostic):
    """A geometry shader that Metal output can't write as a mesh function."""

    code = CODE_PREFIX + "metal-geometry-unsupported"

    def __init__(self, entry, detail, *, reason):
        self.entry = entry
        self.reason_code = reason
        self.missing_capabilities = (f"metal.geometry.{reason}",)
        super().__init__(
            f"{detail}; Metal output runs a geometry shader as a mesh function",
            target="metal",
        )


def _parse(text):
    from ..source_registry import SOURCE_REGISTRY, register_default_sources

    register_default_sources()
    return SOURCE_REGISTRY.get("cgl").parse(text)


class _MeshLowering(GeometryEntry):
    """Writes one geometry stage as a mesh stage."""

    def __init__(self, program, stage, codegen):
        super().__init__(program, stage, "metal")
        self.codegen = codegen
        self.functions = self.called_functions()

    def called_functions(self):
        """The entry and the functions that it calls, directly or through others."""
        declared = [
            function
            for function in [
                *(self.program.functions or []),
                *(self.stage.local_functions or []),
            ]
            if isinstance(function, FunctionNode)
        ]
        found, names = [], set()
        pending = [self.entry]
        while pending:
            function = pending.pop()
            found.append(function)
            called = {
                call_name(node)
                for _parent, _field, _key, node in (
                    slots(function.body) if function.body is not None else ()
                )
                if isinstance(node, FunctionCallNode)
            } - names
            names |= called
            pending += [
                other
                for other in declared
                if other.name in called and other is not self.entry
            ]
        return found

    def refuse(self, detail, reason):
        raise MetalGeometryError(self.entry.name, detail, reason=reason)

    def run(self):
        entry = self.entry
        self.declare_inputs()
        primitive, streams, builtins = self.classify_parameters(entry)
        if self.stage.layout_qualifiers:
            self.refuse(
                f"geometry entry point '{entry.name}' takes streams and also declares GLSL's stage layouts",
                "mixed-geometry-interface",
            )
        if len(streams) > 1:
            self.refuse(
                f"geometry entry point '{entry.name}' writes {len(streams)} vertex streams, and a mesh is one",
                "multiple-streams",
            )
        (stream,) = streams
        _layout, corners = self.input_topology(primitive)
        size = self.take_attribute(entry, "maxvertexcount", required=True)
        if size > _MAX_VERTICES:
            self.refuse(
                f"geometry entry point '{entry.name}' appends up to {size} vertices, and a mesh holds "
                f"{_MAX_VERTICES}",
                "vertex-count",
            )
        self.take_attribute(entry, "instance", required=False)
        self.check_attributes()
        topology = _TOPOLOGIES[stream.param_type.name]
        name = self.codegen.stage_entry_base_name(_STAGE, entry)
        vertex = self.stream_element(stream)
        self.stored = vertex
        # The structures that only buffers and variables hold in the mesh stage.
        self.plain = {vertex, self.input_struct(primitive)}
        mesh_vertex, primitive_struct = self.mesh_structures(
            name, vertex, primitive, topology
        )
        self.plain -= {mesh_vertex.name}
        self.names = {
            key: self.fresh(preferred)
            for key, preferred in {
                "strip": f"{name}_Strip",
                "append": f"{name}_append",
                "invocation": f"{name}_invocation",
                "buffer": f"{name}_input_points",
                "group": "group",
                "groups": "groups",
                "view": "view",
                "vertices": "meshVertices",
                "indices": "meshIndices",
                "primitives": "meshPrimitives",
                "points": "points",
                "state": "strip",
                "made": "primitive",
                "first": "firstVertex",
                "last": "vertexIndex",
            }.items()
        }
        point = primitive.param_type.element_type
        support = self.support(
            name=name,
            vertex=vertex,
            mesh_vertex=mesh_vertex,
            primitive_struct=primitive_struct,
            topology=topology,
            size=size,
            corners=corners,
            point=self.codegen.type_name_string(point),
            arguments=self.arguments(primitive, stream, builtins),
            views=_VIEW in {builtin for _parameter, builtin in builtins},
        )
        ((_key, mesh),) = support.stages.items()
        self.write_streams(stream, topology)
        self.separate_invocation()
        mesh.entry_point.preserve_stage_entry_name = True
        mesh.local_variables = [
            VariableNode(
                self.names["buffer"],
                PointerType(deepcopy(point)),
                qualifiers=["readonly", "buffer"],
            ),
            *(self.stage.local_variables or []),
        ]
        mesh.local_functions = [*(self.stage.local_functions or []), entry]
        # A function of the program that takes the stream appends to it too.
        self.program.functions = [
            *support.functions,
            *(self.program.functions or []),
        ]
        mesh.local_structs = list(self.stage.local_structs or [])
        mesh.local_cbuffers = list(getattr(self.stage, "local_cbuffers", None) or [])
        self.program.structs = [
            *(self.program.structs or []),
            *(
                struct
                for struct in (mesh_vertex, primitive_struct)
                if struct is not None and struct is not self.structs.get(struct.name)
            ),
            *support.structs,
        ]
        return mesh

    def declare_inputs(self):
        """Give each built-in input that the entry's body reads by its name in GLSL a parameter."""
        for name, semantic in _INPUT_SEMANTICS.items():
            readers = [
                function
                for function in self.functions
                if name in identifier_names(function.body)
            ]
            if any(function is not self.entry for function in readers):
                self.refuse(
                    f"a function that geometry entry point '{self.entry.name}' calls reads {name}; give the function a "
                    "parameter for it",
                    "stage-input",
                )
            if not readers:
                continue
            carriers = [
                parameter
                for parameter in self.entry.parameters
                if semantic in {a.name for a in parameter.attributes or []}
            ]
            if not carriers:
                carriers = [
                    ParameterNode(
                        self.fresh(name.replace("gl_", "")),
                        PrimitiveType("int"),
                        attributes=[AttributeNode(semantic)],
                    )
                ]
                self.entry.parameters += carriers
            for *_slot, node in slots(self.entry.body):
                if isinstance(node, IdentifierNode) and node.name == name:
                    node.name = carriers[0].name

    def check_attributes(self):
        for attribute in self.entry.attributes or []:
            if str(attribute.name).lower() not in _ENTRY_ATTRIBUTES:
                self.refuse(
                    f"geometry entry point '{self.entry.name}' has the attribute '{attribute.name}'",
                    "entry-attribute",
                )

    def attribute(self, member):
        """Metal's name for the built-in that ``member`` carries, or ``None``."""
        semantic = self.codegen.semantic_from_node(member)
        if semantic is None:
            return None
        return self.codegen.canonical_metal_semantic(semantic)

    def mesh_structures(self, name, vertex, primitive, topology):
        """The mesh's vertex structure, the stream's own where it serves, and its primitive structure or ``None``."""
        struct = self.structs[vertex]
        found = {member.name: self.attribute(member) for member in struct.members}
        if "position" not in found.values():
            self.refuse(
                f"the vertices of geometry entry point '{self.entry.name}' have no position",
                "position",
            )
        of_primitive = [
            member
            for member in struct.members
            if found[member.name] in _PRIMITIVE_ATTRIBUTES
        ]
        of_vertex = [
            member
            for member in struct.members
            if member not in of_primitive
            and (topology == "point" or found[member.name] != "point_size")
        ]
        self.parts = {}
        of_vertex, of_primitive = (
            [part for member in members for part in self.split(struct, member)]
            for members in (self.separate_clips(struct, of_vertex), of_primitive)
        )
        sized = topology != "point" or "point_size" in found.values()
        # The input vertices lie in a buffer, so their structure keeps its attributes for another entry only.
        linked = _interface_struct_names(self.program, {id(self.entry)})
        primitive_struct = None
        if of_primitive:
            primitive_struct = StructNode(
                self.fresh(f"{name}_Primitive"), deepcopy(of_primitive)
            )
        if (
            sized
            and not self.parts
            and len(of_vertex) == len(struct.members)
            and (vertex != self.input_struct(primitive) or vertex in linked)
        ):
            return struct, primitive_struct
        members = deepcopy(of_vertex)
        if not sized:
            taken = {member.name for member in members}
            size_name = "pointSize"
            while size_name in taken:
                size_name += "_"
            members.append(
                StructMemberNode(
                    size_name,
                    PrimitiveType("float"),
                    attributes=[AttributeNode("gl_PointSize")],
                )
            )
        return StructNode(self.fresh(f"{name}_Vertex"), members), primitive_struct

    def separate_clips(self, struct, members):
        """``members`` with the clip distances of ``struct`` in the form that the stages of Metal take."""
        found = clip_distances(struct)
        varyings = fragment_takes_clip_distances(self.program)
        if found is None or (found.plain and not varyings):
            return members
        taken = {member.name for member in struct.members}
        added, places = clip_distance_members(found, taken, True, varyings)
        for (name, *element), (source, *index) in places:
            text = source + "".join(f"[{i}]" for i in index)
            if element:
                self.parts.setdefault(name, []).append(text)
            else:
                self.parts[name] = text
        return [m for m in members if m.name not in found.members] + added

    def split(self, struct, member):
        """The members of a mesh structure that carry ``member``: one for each array of vectors or matrix in it."""
        leaves = split_member((member.name,), member, member.attributes or [], "metal")
        if len(leaves) == 1 and leaves[0][1] is member:
            return [member]
        taken = {other.name for other in struct.members} | set(self.parts)
        members = []
        for (_name, *indices), part, attributes in leaves:
            part.name = "_".join([member.name, *map(str, indices)])
            while part.name in taken:
                part.name += "_"
            taken.add(part.name)
            part.attributes = attributes
            self.parts[part.name] = member.name + "".join(f"[{i}]" for i in indices)
            members.append(part)
        return members

    @staticmethod
    def input_struct(primitive):
        return getattr(primitive.param_type.element_type, "name", None)

    def arguments(self, primitive, stream, builtins):
        """The arguments with which the mesh entry calls the shader's body, as text."""
        sources = {
            primitive.name: self.names["points"],
            stream.name: self.names["state"],
        }
        for parameter, builtin in builtins:
            source = _RUN_INPUTS[builtin].format_map(self.names)
            if parameter.param_type.name == "int":
                source = f"int({source})"
            sources[parameter.name] = source
        return ", ".join(sources[parameter.name] for parameter in self.entry.parameters)

    def support(
        self,
        *,
        name,
        vertex,
        mesh_vertex,
        primitive_struct,
        topology,
        size,
        corners,
        point,
        arguments,
        views,
    ):
        """The program of the mesh entry, the stream's state and the function that appends a vertex."""
        names = self.names
        index_type, before = _PRIMITIVES[topology]
        count = max(size - before, 1)
        parameters = [
            f"uvec3 {names['group']} @gl_WorkGroupID",
            f"uvec3 {names['groups']} @gl_NumWorkGroups",
            f"@vertices out {mesh_vertex.name} {names['vertices']}[{size}]",
            f"@indices out {index_type} {names['indices']}[{count}]",
        ]
        if views:
            parameters.insert(2, f"uint {names['view']} @{_VIEW}")
        if primitive_struct is not None:
            parameters.append(
                f"@primitives out {primitive_struct.name} {names['primitives']}[{count}]"
            )
        stored = f"{names['state']}.vertices"
        strips = topology != "point"
        made, first = (
            (names["made"], names["first"])
            if strips
            else (names["last"], names["last"])
        )
        writes = {
            "write_vertex": (
                self.write_members(
                    mesh_vertex, vertex, f"{stored}[{names['last']}]", names["vertices"]
                ).format(names["last"])
            ),
            "write_primitive": (
                self.write_members(
                    primitive_struct, None, f"{stored}[{first}]", names["primitives"]
                ).format(made)
            ),
        }
        if strips:
            writes["write_corners"] = _CORNERS[topology].format(**names)
        cleared = ["count", *(("length", "primitives") if strips else ())]
        return _parse(
            _SUPPORT.format(
                **names,
                vertex=vertex,
                entry=name,
                topology=topology,
                size=size,
                corners=corners,
                point=point,
                arguments=arguments,
                parameters=", ".join(parameters),
                strip_members=(
                    f"uint places[{size}]; uint length; uint primitives;"
                    if strips
                    else ""
                ),
                place=_PLACE.format(before=before) if strips else "",
                start=" ".join(f"{names['state']}.{part} = 0u;" for part in cleared),
                finish=(_STRIPS if strips else _POINTS).format(
                    **names, **writes, before=before
                ),
            )
        )

    def write_members(self, struct, same, source, target):
        """The statements that write the output ``target[{}]`` of type ``struct`` from the stored vertex ``source``."""
        if struct is None:
            return ""
        if struct.name == same:
            return f"{target}[{{}}] = {source};"
        value = f"{target}Value"
        lines = [f"{struct.name} {value};"]
        stored = {
            member.name: member.name for member in self.structs[self.stored].members
        }
        stored.update(self.parts)
        for member in struct.members:
            place = stored.get(member.name)
            if isinstance(place, list):
                lines += [
                    f"{value}.{member.name}[{index}] = {source}.{element};"
                    for index, element in enumerate(place)
                ]
                continue
            given = "1.0" if place is None else f"{source}.{place}"
            lines.append(f"{value}.{member.name} = {given};")
        return "\n".join([*lines, f"{target}[{{}}] = {value};"])

    def write_streams(self, stream, topology):
        """Append to the strip where the shader appends to its stream, in the entry and in the functions it calls."""
        strip = NamedType(self.names["strip"])
        stream_kind = stream.param_type.name
        for function in self.functions:
            if function.get_annotation(_STREAM_OF) is not None:
                self.refuse(
                    f"function '{function.name}' appends to the streams of geometry entry points "
                    f"'{function.get_annotation(_STREAM_OF)}' and '{self.entry.name}', whose meshes differ",
                    "shared-stream-function",
                )
            names = set()
            for parameter in function.parameters or []:
                kind = getattr(parameter.param_type, "name", None)
                if kind in _TOPOLOGIES:
                    if (
                        kind != stream_kind
                        or self.stream_element(parameter) != self.stored
                    ):
                        self.refuse(
                            f"function '{function.name}' takes a stream that geometry entry point "
                            f"'{self.entry.name}' does not have",
                            "stream-function",
                        )
                    names.add(parameter.name)
                    parameter.param_type = deepcopy(strip)
                    parameter.qualifiers = ["inout"]
            if names:
                function.add_annotation(_STREAM_OF, self.entry.name)
                self.write_stream_calls(function, names, topology)

    def write_stream_calls(self, function, names, topology):
        for parent, field, key, node in list(slots(function.body)):
            method = stream_method(node, names)
            if method is None:
                continue
            called, arguments, stream = method
            if not isinstance(parent, ExpressionStatementNode):
                self.refuse(
                    f"stream method {called}() is used as a value", "stream-value"
                )
            if called == "Append" and len(arguments) == 1:
                call = FunctionCallNode(
                    IdentifierNode(self.names["append"]),
                    [IdentifierNode(stream), *arguments],
                )
                set_child(parent, field, key, call)
            elif called == "RestartStrip" and not arguments:
                restart = [
                    ExpressionStatementNode(
                        AssignmentNode(
                            MemberAccessNode(IdentifierNode(stream), "length"),
                            LiteralNode(0, PrimitiveType("uint")),
                        )
                    )
                ]
                replace_statement(
                    function.body, parent, [] if topology == "point" else restart
                )
            else:
                self.refuse(
                    f"stream method {called}() is not Append(v) or RestartStrip()",
                    "stream-method",
                )

    def separate_invocation(self):
        """Make the entry the plain function that the mesh entry calls."""
        entry = self.entry
        entry.name = self.names["invocation"]
        entry.attributes, entry.qualifiers = [], []
        for parameter in entry.parameters:
            parameter.attributes = []
            if getattr(parameter.param_type, "name", None) != self.names["strip"]:
                parameter.qualifiers = []


def lower_metal_geometry(ast, codegen, target_stage=None):
    """Return ``(ast, target_stage)`` with each geometry stage written as a mesh stage.

    ``codegen`` is the Metal emitter, whose ``semantic_from_node`` reads semantics. A requested ``geometry`` stage
    becomes ``mesh``. Returns ``ast`` itself when it has no such stage; raises :class:`MetalGeometryError` or
    :class:`..semantics.hlsl_geometry_streams.HlslGeometryStreamUnsupportedError` for one that a mesh function can't
    run.
    """
    stages = getattr(ast, "stages", None) or {}
    keys = [
        key
        for key, stage in stages.items()
        if normalize_stage_name(key) == _STAGE and stage.entry_point is not None
    ]
    if not keys or target_stage not in (None, _STAGE):
        return ast, target_stage
    if any(normalize_stage_name(key) == "mesh" for key in stages):
        entry = stages[keys[0]].entry_point.name
        raise MetalGeometryError(
            entry,
            f"the program of geometry entry point '{entry}' has a mesh stage too",
            reason="mesh-stage",
        )
    ast = deepcopy(ast)
    raise_geometry_streams_for_metal(ast)
    rebuilt, plain = StageMap(), set()
    for key, stage in ast.stages.items():
        if key not in keys:
            rebuilt.append(key, stage)
            continue
        lowering = _MeshLowering(ast, stage, codegen)
        rebuilt.append(ShaderStage.MESH, lowering.run())
        plain |= lowering.plain
    ast.stages = rebuilt
    _strip_interface(ast, plain, codegen)
    return ast, ("mesh" if target_stage == _STAGE else target_stage)


def _strip_interface(ast, names, codegen):
    """Take the semantics and the interpolation from the structures ``names``, and those that they hold, where no entry
    takes or returns them."""
    interface = _interface_struct_names(ast, set())
    names, structs = names - interface, {struct.name: struct for struct in ast.structs}
    found = list(names)
    while found:
        for member in getattr(structs.get(found.pop()), "members", None) or []:
            kind = member.member_type
            while isinstance(kind, ArrayType):
                kind = kind.element_type
            name = getattr(kind, "name", None)
            if name in structs and name not in names | interface:
                names.add(name)
                found.append(name)
    for struct in ast.structs:
        if struct.name not in names:
            continue
        for member in struct.members:
            dropped = {codegen.semantic_from_node(member), *INTERPOLATION, "location"}
            member.attributes = [
                attribute
                for attribute in member.attributes or []
                if attribute.name not in dropped
            ]
