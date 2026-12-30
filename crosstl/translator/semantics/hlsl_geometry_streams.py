"""GLSL-style geometry stages rewritten into HLSL's stream form for HLSL targets and Metal.

The GLSL importer, and CrossGL written the GLSL way, declares a geometry stage's primitives as stage layouts and its
interface as per-vertex input arrays and stage outputs, and emits a vertex by writing the outputs and calling
``EmitVertex()`` (GLSL 4.60 sections 4.3.4, 4.3.6, 4.4.1.2, 4.4.2.2 and 8.16)::

    in vec2 uv @location(0)[];
    out vec2 outUv @location(0);
    geometry {
        layout(triangles, invocations = 2) in;
        layout(triangle_strip, max_vertices = 3) out;
        void main() { gl_Position = gl_in[0].gl_Position; outUv = uv[0]; EmitVertex(); EndPrimitive(); }
    }

HLSL has no stage-level interface variables. A geometry shader receives its primitive as a topology-qualified array
parameter and appends output vertices to a stream object (HLSL shader model 4 geometry shader object,
``[maxvertexcount(N)]``, ``[instance(N)]``). The DirectX emitter lowers that form, which the HLSL importer writes; it
printed the GLSL form unchanged, with undeclared ``gl_Position`` and ``EmitVertex``. :func:`raise_glsl_geometry_streams`
rewrites a GLSL-style geometry stage into it:

* ``layout(points|lines|lines_adjacency|triangles|triangles_adjacency) in`` becomes the input array's
  ``point|line|lineadj|triangle|triangleadj`` qualifier and length, ``invocations = N`` becomes ``@instance(N)``,
  and ``layout(points|line_strip|triangle_strip, max_vertices = N) out`` becomes a ``PointStream``, ``LineStream``
  or ``TriangleStream`` parameter and ``@maxvertexcount(N)``;
* each per-vertex input array becomes a member of a ``GeometryInput`` structure, and ``gl_in[i].gl_Position`` its
  ``gl_Position`` member: ``name[i]`` reads ``input[i].name``, ``name.length()`` is the vertex count, and any other
  use of the array reads a local copy;
* each output, and each of ``gl_Position``, ``gl_Layer``, ``gl_ViewportIndex`` and ``gl_PrimitiveID`` the stage
  writes, becomes a member of a ``GeometryOutput`` structure held in a local ``output``. ``EmitVertex()`` appends
  it to the stream and ``EndPrimitive()`` restarts the strip. GLSL leaves the outputs undefined after
  ``EmitVertex()``, so keeping their values is a valid refinement. HLSL declares the three integer built-ins
  ``uint``, so a write converts its ``int`` value and a read converts back;
* ``gl_PrimitiveIDIn``, ``gl_InvocationID`` and ``gl_ViewIndex`` read ``uint`` entry parameters carrying
  ``SV_PrimitiveID``, ``SV_GSInstanceID`` and ``SV_ViewID``, converted to GLSL's ``int``;
* helpers that use the interface, directly or through the helpers they call, take the input array, the output
  structure and the stream as extra parameters;
* a stage that writes several vertex streams (outputs declared ``@stream(N)``, ``EmitStreamVertex(N)`` and
  ``EndStreamPrimitive(N)`` with constant ``N``; GLSL 4.60 sections 4.4.2.2 and 8.16) gets one structure, local and
  ``PointStream`` parameter per stream, ``GeometryOutputN``, ``outputN`` and ``streamN``, in stream order, which is
  how HLSL numbers them. The built-in outputs belong to stream 0. ``EmitStreamVertex(N)`` appends ``outputN`` to
  ``streamN``, and ``EmitVertex()`` is ``EmitStreamVertex(0)``.

Members keep their location, built-in and interpolation attributes, so a varying takes the semantic the neighbouring
stages give the same location. Several streams with an output primitive other than points (which neither GLSL nor
HLSL links), a default stream set by ``layout(stream = N) out``, interface blocks and helpers that another stage also calls are refused with
:class:`HlslGeometryStreamUnsupportedError`.
"""

from __future__ import annotations

from dataclasses import dataclass

from .. import ast as A
from ..codegen.hlsl_glsl_tessellation import raise_glsl_tessellation_stages
from ..codegen.hlsl_glsl_tessellation_helpers import separate_shadowing_names
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .hub_types import call_name
from .interface_block_variables import split_interface_blocks
from .rewrite import get_child, set_child
from .stage_builtin_varyings import name_stage_builtins
from .stage_varyings import (
    FreshNames,
    explicit_location,
    int_literal,
    literal_int,
    rewrite_array_reads,
    slots,
)
from .stage_varyings import stage_name as _stage_name
from .stage_varyings import stages as _stages

__all__ = [
    "EMPTY_STREAM_VERTEX_ATTRIBUTE",
    "HlslGeometryStreamUnsupportedError",
    "raise_geometry_streams_for_metal",
    "raise_glsl_geometry_streams",
]

# Marks the vertex structure of a stream with no outputs, and the input vertex of a program that reads no input.
# The DirectX emitter keeps it empty: a padding member would need a semantic, since the structure is part of the
# entry's signature, and an empty one declares none.
EMPTY_STREAM_VERTEX_ATTRIBUTE = "crossgl_empty_stream_vertex"

_HLSL_TARGETS = frozenset(
    {"directx", "hlsl", "dx11", "dx12", "d3d11", "d3d12", "slang"}
)
# Metal output writes the stream form as a mesh function (:mod:`..codegen.metal_geometry_stages`).
_METAL = "metal"
_RAISED_STAGES = frozenset(
    {"geometry", "tessellation_control", "tessellation_evaluation"}
)
_INPUT_TOPOLOGIES = {
    "points": ("point", 1),
    "lines": ("line", 2),
    "lines_adjacency": ("lineadj", 4),
    "triangles": ("triangle", 3),
    "triangles_adjacency": ("triangleadj", 6),
}
_OUTPUT_TOPOLOGIES = {
    "points": "PointStream",
    "line_strip": "LineStream",
    "triangle_strip": "TriangleStream",
}
# Built-in outputs: member name and HLSL type. HLSL declares the integer ones uint (SV_RenderTargetArrayIndex,
# SV_ViewportArrayIndex and SV_PrimitiveID), GLSL int.
_OUTPUT_BUILTINS = {
    "gl_Position": ("position", "vec4"),
    "gl_Layer": ("layer", "uint"),
    "gl_ViewportIndex": ("viewportIndex", "uint"),
    "gl_PrimitiveID": ("primitiveID", "uint"),
}
# Built-in inputs read from entry parameters: the CrossGL semantic of the parameter and its preferred name.
_PARAMETER_BUILTINS = {
    "gl_PrimitiveIDIn": ("gl_PrimitiveID", "primitiveID"),
    "gl_InvocationID": ("gl_InvocationID", "invocationID"),
    "gl_ViewIndex": ("gl_ViewIndex", "viewIndex"),
}
_GL_IN_MEMBERS = {"gl_Position": "position"}
_REFUSED_BUILTINS = {
    "gl_PointSize": "point-size",
    "gl_ClipDistance": "clip-distance",
    "gl_CullDistance": "cull-distance",
}
_STREAM_METHODS = {
    "EmitVertex": "Append",
    "EndPrimitive": "RestartStrip",
    "EmitStreamVertex": "Append",
    "EndStreamPrimitive": "RestartStrip",
}
_NUMBERED_STREAM_CALLS = frozenset({"EmitStreamVertex", "EndStreamPrimitive"})
# D3D11_SO_STREAM_COUNT; GLSL's gl_MaxVertexStreams is at least 4.
_MAX_STREAMS = 4
_INTERPOLATION = frozenset({"flat", "noperspective", "centroid", "sample", "smooth"})
_DROPPED_ATTRIBUTES = frozenset({"input", "output", "in", "out", "stream"})
_PER_VERTEX_BLOCK_MEMBERS = frozenset(
    {"gl_Position", "gl_PointSize", "gl_ClipDistance", "gl_CullDistance"}
)


class HlslGeometryStreamUnsupportedError(TranslationDiagnostic):
    """A GLSL-style geometry stage construct HLSL's stream form cannot carry yet."""

    def __init__(self, target, detail, *, reason):
        self.reason_code = reason
        self.missing_capabilities = (f"{target}.geometry-stream.{reason}",)
        metal = target == _METAL
        form = (
            "Metal output runs a geometry shader as a mesh function"
            if metal
            else "HLSL geometry shaders take their primitive as an entry parameter and append vertices to a stream "
            "object"
        )
        super().__init__(
            f"{detail}; {form}",
            target=target,
            code=f"{CODE_PREFIX}{'metal' if metal else 'hlsl'}-geometry-stream-unsupported",
        )


def raise_glsl_geometry_streams(program, target) -> int:
    """Rewrite GLSL-style geometry and tessellation stages of ``program`` for HLSL; returns how many changed."""
    target = str(target or "").lower()
    if not isinstance(program, A.ShaderNode) or target not in _HLSL_TARGETS:
        return 0
    return _raise_stages(program, target, _RAISED_STAGES)


def raise_geometry_streams_for_metal(program) -> int:
    """Rewrite GLSL-style geometry stages of ``program`` for Metal output, which has its own form of GLSL's tessellation
    stages; returns how many changed."""
    return _raise_stages(program, _METAL, frozenset({"geometry"}))


def _raise_stages(program, target, raised):
    stages = _stages(program)
    if len(stages) == 1 and _takes_no_parameters(stages[0]):
        split_interface_blocks(program, stages[0])
    name_stage_builtins(program, target, raised)
    changed = 0
    if "tessellation_control" in raised:
        changed = raise_glsl_tessellation_stages(program, target)
    for stage in _stages(program):
        if _stage_name(stage) != "geometry":
            continue
        if not _takes_no_parameters(stage):
            continue
        _GeometryRaising(program, stage, target).run()
        changed += 1
    return changed


def _takes_no_parameters(stage):
    entry = getattr(stage, "entry_point", None)
    return (
        _stage_name(stage) in _RAISED_STAGES
        and entry is not None
        and not getattr(entry, "parameters", None)
        and isinstance(getattr(entry, "body", None), A.BlockNode)
    )


@dataclass(frozen=True)
class _Stream:
    """A vertex stream: its vertex structure, the local holding its outputs and its stream parameter."""

    index: int
    struct: str
    output: str
    stream: str
    type: A.NamedType

    @staticmethod
    def key(kind, index):
        return f"{kind}{index}"

    @property
    def output_key(self):
        return self.key("output", self.index)

    @property
    def stream_key(self):
        return self.key("stream", self.index)


class _GeometryRaising:
    def __init__(self, program, stage, target):
        self.program = program
        self.stage = stage
        self.entry = stage.entry_point
        self.target = target
        self.fresh = FreshNames(program)
        functions = list(getattr(program, "functions", None) or []) + list(
            getattr(stage, "local_functions", None) or []
        )
        # Overloads share a name, and take the same parts of the interface.
        self.functions = {}
        for function in functions:
            if isinstance(function, A.FunctionNode):
                self.functions.setdefault(function.name, []).append(function)

    def refuse(self, detail, reason):
        raise HlslGeometryStreamUnsupportedError(self.target, detail, reason=reason)

    def run(self):
        entry = self.entry
        if not _is_void(getattr(entry, "return_type", None)):
            self.refuse(
                f"geometry entry point '{entry.name}' returns a value", "entry-return"
            )
        topology, count, invocations, stream_kind, max_vertices = self.layouts()
        reachable = self.reachable([entry])
        self.separate_shadows(reachable)
        helpers = [function for function in reachable if function is not entry]
        inputs, outputs = self.interface(reachable)
        used = set()
        for function in reachable:
            used |= _identifier_names(function.body)
        self.refuse_unsupported(reachable, used)

        stream_of = self.output_streams(outputs)
        streams = self.streams(reachable, stream_of, stream_kind)
        input_struct = self.fresh("GeometryInput")
        input_name = self.fresh("input")
        input_members, input_struct_node = self.input_structure(
            input_struct, inputs, used
        )
        output_members, output_struct_nodes = self.output_structures(
            streams, outputs, stream_of, used
        )
        self.program.structs = list(getattr(self.program, "structs", None) or []) + [
            input_struct_node,
            *output_struct_nodes,
        ]

        builtin_parameters = {}
        for builtin in sorted(set(_PARAMETER_BUILTINS) & used):
            semantic, preferred = _PARAMETER_BUILTINS[builtin]
            builtin_parameters[builtin] = (self.fresh(preferred), semantic)

        input_type = A.ArrayType(A.NamedType(input_struct), int_literal(count))
        tokens = [(input_name, input_type, [], "input")]
        for stream in streams:
            tokens += [
                (
                    stream.output,
                    A.NamedType(stream.struct),
                    ["inout"],
                    stream.output_key,
                ),
                (stream.stream, stream.type, ["inout"], stream.stream_key),
            ]
        tokens += [
            (name, A.PrimitiveType("uint"), [], builtin)
            for builtin, (name, _semantic) in builtin_parameters.items()
        ]
        needs = self.needs(reachable, inputs, output_members, builtin_parameters)
        self.refuse_shared_helpers([helper for helper in helpers if needs[helper.name]])

        for function in reachable:
            self.rewrite_function(
                function,
                count,
                inputs,
                input_name,
                input_members,
                output_members,
                streams,
                builtin_parameters,
            )
        for helper in helpers:
            helper.parameters = list(helper.parameters or []) + [
                A.ParameterNode(name, type_node, qualifiers=list(qualifiers))
                for name, type_node, qualifiers, key in tokens
                if key in needs[helper.name]
            ]
        self.thread_arguments(reachable, needs, tokens)

        entry.parameters = [
            A.ParameterNode(input_name, input_type, qualifiers=[topology]),
            *(
                A.ParameterNode(
                    name,
                    A.PrimitiveType("uint"),
                    attributes=[A.AttributeNode(semantic)],
                )
                for name, semantic in builtin_parameters.values()
            ),
            # HLSL numbers the streams in parameter order (D3D11 geometry shader ``dcl_stream``).
            *(
                A.ParameterNode(stream.stream, stream.type, qualifiers=["inout"])
                for stream in streams
            ),
        ]
        entry.attributes = list(getattr(entry, "attributes", None) or [])
        if invocations is not None:
            entry.attributes.append(
                A.AttributeNode("instance", [int_literal(invocations)])
            )
        entry.attributes.append(
            A.AttributeNode("maxvertexcount", [int_literal(max_vertices)])
        )
        entry.body.statements[0:0] = [
            A.VariableNode(name=stream.output, var_type=A.NamedType(stream.struct))
            for stream in streams
        ]
        self.stage.layout_qualifiers = []
        self.drop_interface_declarations(inputs, outputs)

    def layouts(self):
        topology = stream_kind = max_vertices = invocations = None
        count = None
        for layout in getattr(self.stage, "layout_qualifiers", None) or []:
            direction = str(getattr(layout, "direction", "") or "").lower()
            for entry in getattr(layout, "entries", None) or []:
                name = str(getattr(entry, "name", ""))
                arguments = list(getattr(entry, "arguments", None) or [])
                if direction == "in" and name in _INPUT_TOPOLOGIES:
                    topology, count = _INPUT_TOPOLOGIES[name]
                elif direction == "in" and name == "invocations":
                    invocations = self.layout_int(name, arguments)
                elif direction == "out" and name in _OUTPUT_TOPOLOGIES:
                    stream_kind = _OUTPUT_TOPOLOGIES[name]
                elif direction == "out" and name == "max_vertices":
                    max_vertices = self.layout_int(name, arguments)
                elif direction == "out" and name == "stream":
                    # The default stream applies to the outputs declared after it, an order CrossGL's stage
                    # layouts do not keep; outputs name their stream with @stream(N) instead.
                    if self.layout_int(name, arguments) != 0:
                        self.refuse(
                            "the geometry stage sets the default vertex stream to "
                            f"{self.layout_int(name, arguments)}",
                            "multiple-streams",
                        )
                else:
                    self.refuse(
                        f"geometry layout '{name}' on the {direction or 'stage'} interface has no HLSL form",
                        "layout-entry",
                    )
        if topology is None:
            self.refuse(
                "the geometry stage declares no input primitive layout",
                "input-primitive",
            )
        if stream_kind is None or max_vertices is None:
            self.refuse(
                "the geometry stage declares no output primitive and max_vertices layout",
                "output-primitive",
            )
        return topology, count, invocations, stream_kind, max_vertices

    def layout_int(self, name, arguments):
        value = literal_int(arguments[0]) if len(arguments) == 1 else None
        if value is None or value < 0:
            self.refuse(
                f"geometry layout '{name}' needs a constant integer", "layout-value"
            )
        return value

    def reachable(self, roots):
        found, pending = [], list(roots)
        while pending:
            function = pending.pop(0)
            if any(function is seen for seen in found):
                continue
            found.append(function)
            for _parent, _field, _key, node in slots(function.body):
                if isinstance(node, A.FunctionCallNode):
                    pending += [
                        callee
                        for callee in self.functions.get(call_name(node), [])
                        if callee is not self.entry
                    ]
        return found

    def other_stage_functions(self):
        roots = [
            stage.entry_point
            for stage in _stages(self.program)
            if stage is not self.stage
            and getattr(stage, "entry_point", None) is not None
        ]
        return self.reachable(roots) if roots else []

    def separate_shadows(self, functions):
        """Rename the parameters and locals that hide a variable of the stage's interface."""
        variables = [
            *(getattr(self.stage, "local_variables", None) or []),
            *(getattr(self.program, "global_variables", None) or []),
        ]
        names = {variable.name for variable in variables if _direction(variable)}
        separate_shadowing_names(functions, names, self.fresh.names)

    def interface(self, reachable):
        """The stage's per-vertex inputs and outputs, as ``{name: variable}``, in declaration order."""
        used = set()
        for function in reachable:
            used |= _identifier_names(function.body)
        others = set()
        for function in self.other_stage_functions():
            others |= _identifier_names(function.body)
        inputs, outputs = {}, {}
        self.declared_builtins = []
        local = list(getattr(self.stage, "local_variables", None) or [])
        shared = list(getattr(self.program, "global_variables", None) or [])
        single_stage = len(_stages(self.program)) == 1
        for variable in local + shared:
            direction = _direction(variable)
            if direction is None:
                continue
            if _is_declared_builtin(variable):
                # The SPIR-V importer declares the built-ins a stage uses; they lower as the undeclared ones do.
                self.declared_builtins.append(variable)
                continue
            is_shared = any(variable is other for other in shared)
            # An unused varying still occupies its slot of the signature the neighbouring stages link with, so
            # every one the stage declares is kept; a shader-level one belongs to this stage when no other
            # stage could own it.
            if variable.name not in used and is_shared and not single_stage:
                continue
            if is_shared and variable.name in others:
                self.refuse(
                    f"interface variable '{variable.name}' is used by the geometry stage and another stage",
                    "shared-interface-variable",
                )
            (inputs if direction == "input" else outputs)[variable.name] = variable
        for struct in getattr(self.program, "structs", None) or []:
            names = _interface_block_names(struct)
            if names is not None and names & used:
                self.refuse(
                    f"interface block '{struct.name}' is used by the geometry stage",
                    "interface-block",
                )
        return inputs, outputs

    def refuse_unsupported(self, reachable, used):
        for builtin, reason in _REFUSED_BUILTINS.items():
            if builtin in used:
                self.refuse(
                    f"the geometry stage uses {builtin}, which HLSL output does not carry yet",
                    reason,
                )
        for function in reachable:
            for parent, _field, _key, node in slots(function.body):
                if isinstance(node, A.MemberAccessNode) and _is_gl_in(node.object_expr):
                    if node.member not in _GL_IN_MEMBERS:
                        reason = _REFUSED_BUILTINS.get(node.member, "input-builtin")
                        self.refuse(
                            f"the geometry stage reads gl_in[].{node.member}", reason
                        )
        for struct in getattr(self.program, "structs", None) or []:
            if _is_per_vertex_block(struct) and self.declared_stream(
                struct, f"block '{struct.name}'"
            ):
                self.refuse(
                    "the gl_PerVertex block is redeclared on a numbered vertex stream",
                    "per-vertex-stream",
                )

    # Vertex streams. GLSL associates each output with a stream (``@stream(N)``, else stream 0; the built-in
    # outputs belong to stream 0) and EmitStreamVertex(N) emits the outputs of stream N (GLSL 4.60 sections
    # 4.4.2.2 and 8.16). HLSL gives each stream its own vertex structure and stream object.

    def declared_stream(self, node, what):
        for attribute in getattr(node, "attributes", None) or []:
            if str(getattr(attribute, "name", "")).lower() != "stream":
                continue
            arguments = list(getattr(attribute, "arguments", None) or [])
            value = literal_int(arguments[0]) if len(arguments) == 1 else None
            if value is None:
                self.refuse(
                    f"{what} names a vertex stream that is not a constant integer",
                    "stream-index",
                )
            return self.stream_index(value, what)
        return 0

    def stream_index(self, value, what):
        if not 0 <= value < _MAX_STREAMS:
            self.refuse(
                f"{what} names vertex stream {value}; HLSL geometry shaders write streams 0 to "
                f"{_MAX_STREAMS - 1}",
                "stream-index",
            )
        return value

    def call_stream(self, function, node):
        """The stream a call of ``EmitVertex``, ``EndPrimitive`` or their numbered forms writes."""
        name = call_name(node)
        arguments = list(node.arguments or [])
        if name not in _NUMBERED_STREAM_CALLS:
            if arguments:
                self.refuse(f"{name} takes no arguments", "stream-call-arguments")
            return 0
        value = literal_int(arguments[0]) if len(arguments) == 1 else None
        if value is None:
            self.refuse(
                f"'{function.name}' calls {name} without a constant integer stream",
                "stream-index",
            )
        return self.stream_index(
            value, f"'{function.name}' calls {name}({value}), which"
        )

    def output_streams(self, outputs):
        return {
            name: self.declared_stream(variable, f"output '{name}'")
            for name, variable in outputs.items()
        }

    def streams(self, reachable, stream_of, stream_kind):
        """One :class:`_Stream` per stream up to the highest the stage declares or writes."""
        indices = {0, *stream_of.values()}
        for function in reachable:
            for _p, _f, _k, node in slots(function.body):
                if (
                    isinstance(node, A.FunctionCallNode)
                    and call_name(node) in _STREAM_METHODS
                ):
                    indices.add(self.call_stream(function, node))
        count = max(indices) + 1
        if count == 1:
            names = [("GeometryOutput", "output", "stream")]
        else:
            # GLSL links a program that writes several streams only with points output (OpenGL 4.6 section
            # 11.3.4.2), and HLSL writes several streams only to PointStream objects.
            if stream_kind != "PointStream":
                self.refuse(
                    f"the geometry stage writes vertex streams 0 to {count - 1} with a {stream_kind}",
                    "multiple-streams-topology",
                )
            names = [
                (f"GeometryOutput{k}", f"output{k}", f"stream{k}") for k in range(count)
            ]
        streams = []
        for index, (struct, output, stream) in enumerate(names):
            struct = self.fresh(struct)
            streams.append(
                _Stream(
                    index,
                    struct,
                    self.fresh(output),
                    self.fresh(stream),
                    A.NamedType(stream_kind, [A.NamedType(struct)]),
                )
            )
        return streams

    def input_structure(self, name, inputs, used):
        members, nodes, taken = {}, [], set()
        for variable in inputs.values():
            var_type = getattr(variable, "var_type", None)
            if not isinstance(var_type, A.ArrayType):
                self.refuse(
                    f"geometry input '{variable.name}' is not a per-vertex array",
                    "input-array",
                )
            member = _unique(variable.name, taken)
            members[variable.name] = member
            nodes.append(
                _member(member, var_type.element_type, variable, interpolation=False)
            )
        if "gl_in" in used:
            member = _unique(_GL_IN_MEMBERS["gl_Position"], taken)
            members["gl_in.gl_Position"] = member
            nodes.append(
                A.StructMemberNode(
                    member,
                    A.VectorType(A.PrimitiveType("float"), 4),
                    attributes=[A.AttributeNode("gl_Position")],
                )
            )
        if self.target == _METAL:
            nodes.sort(key=_buffer_order)
        # A program that reads no input still takes the input primitive; its vertex has no members, and a
        # placeholder member would need a semantic the previous stage does not write.
        return members, A.StructNode(
            name,
            nodes,
            attributes=(
                [] if nodes else [A.AttributeNode(EMPTY_STREAM_VERTEX_ATTRIBUTE)]
            ),
        )

    def output_structures(self, streams, outputs, stream_of, used):
        """Each stream's vertex structure, and ``{output: (stream, member, HLSL type or None)}``."""
        members = {}
        nodes = {stream.index: [] for stream in streams}
        taken = {stream.index: set() for stream in streams}
        for variable in outputs.values():
            index = stream_of[variable.name]
            member = _unique(variable.name, taken[index])
            members[variable.name] = (index, member, None)
            nodes[index].append(
                _member(member, variable.var_type, variable, interpolation=True)
            )
        for builtin, (preferred, type_name) in _OUTPUT_BUILTINS.items():
            if builtin not in used:
                continue
            member = _unique(preferred, taken[0])
            members[builtin] = (0, member, type_name)
            type_node = (
                A.VectorType(A.PrimitiveType("float"), 4)
                if type_name == "vec4"
                else A.PrimitiveType(type_name)
            )
            nodes[0].append(
                A.StructMemberNode(
                    member, type_node, attributes=[A.AttributeNode(builtin)]
                )
            )
        return members, [
            A.StructNode(
                stream.struct,
                nodes[stream.index],
                attributes=(
                    []
                    if nodes[stream.index]
                    else [A.AttributeNode(EMPTY_STREAM_VERTEX_ATTRIBUTE)]
                ),
            )
            for stream in streams
        ]

    def needs(self, reachable, inputs, output_members, builtin_parameters):
        """Which of the input, output, stream and built-in parameters each function needs."""
        needs = {}
        for function in reachable:
            names = _identifier_names(function.body)
            direct = set()
            if names & (set(inputs) | {"gl_in"}):
                direct.add("input")
            for name in names & set(output_members):
                direct.add(_Stream.key("output", output_members[name][0]))
            for _p, _f, _k, node in slots(function.body):
                if (
                    isinstance(node, A.FunctionCallNode)
                    and call_name(node) in _STREAM_METHODS
                ):
                    index = self.call_stream(function, node)
                    direct.add(_Stream.key("stream", index))
                    if _STREAM_METHODS[call_name(node)] == "Append":
                        direct.add(_Stream.key("output", index))
            direct |= names & set(builtin_parameters)
            needs[function.name] = needs.get(function.name, set()) | direct
        changed = True
        while changed:
            changed = False
            for function in reachable:
                for _p, _f, _k, node in slots(function.body):
                    if not isinstance(node, A.FunctionCallNode):
                        continue
                    inherited = needs.get(call_name(node), set())
                    if not inherited <= needs[function.name]:
                        needs[function.name] |= inherited
                        changed = True
        return needs

    def refuse_shared_helpers(self, helpers):
        others = self.other_stage_functions()
        for helper in helpers:
            if any(helper is other for other in others):
                self.refuse(
                    f"helper '{helper.name}' uses the geometry interface and is also called by another stage",
                    "shared-helper",
                )

    def rewrite_function(
        self,
        function,
        count,
        inputs,
        input_name,
        input_members,
        output_members,
        streams,
        builtin_parameters,
    ):
        body = function.body
        for parent, field, key, node in list(slots(body)):
            if _is_length_call(node, set(inputs) | {"gl_in"}):
                set_child(parent, field, key, int_literal(count))
        if "gl_in" in _identifier_names(body):
            source = _input_member(input_name, input_members["gl_in.gl_Position"])
            if rewrite_array_reads(
                function, "gl_in", None, count, {"gl_Position": source}, self.refuse
            ):
                self.refuse(
                    f"'{function.name}' uses gl_in other than through gl_in[i].gl_Position",
                    "input-builtin",
                )
        prologue = []
        for name, variable in inputs.items():
            if name in _identifier_names(body):
                prologue += rewrite_array_reads(
                    function,
                    name,
                    variable.var_type.element_type,
                    count,
                    {None: _input_member(input_name, input_members[name])},
                    self.refuse,
                )
        for parent, field, key, node in list(slots(body)):
            if get_child(parent, field, key) is not node:
                continue  # replaced together with its parent
            replacement = self.replacement(
                function, parent, node, output_members, streams, builtin_parameters
            )
            if replacement is not None:
                set_child(parent, field, key, replacement)
        body.statements[0:0] = prologue

    def replacement(self, function, parent, node, output_members, streams, builtins):
        if isinstance(node, A.FunctionCallNode) and call_name(node) in _STREAM_METHODS:
            stream = streams[self.call_stream(function, node)]
            method = _STREAM_METHODS[call_name(node)]
            arguments = [A.IdentifierNode(stream.output)] if method == "Append" else []
            return A.FunctionCallNode(
                A.MemberAccessNode(A.IdentifierNode(stream.stream), method), arguments
            )
        if isinstance(node, A.AssignmentNode) and isinstance(
            node.target, A.IdentifierNode
        ):
            found = output_members.get(node.target.name)
            if found is not None and found[2] == "uint":
                if node.operator != "=":
                    self.refuse(
                        f"compound assignment to {node.target.name}", "builtin-update"
                    )
                # ``left`` and ``right`` alias ``target`` and ``value``; generators read either.
                node.target = node.left = _output_member(
                    streams[found[0]].output, found[1]
                )
                value = self.replacement(
                    function, node, node.value, output_members, streams, builtins
                )
                # The value's own slot is stale once wrapped, so its root is rewritten here; the nodes below
                # it keep their parents and are rewritten by the caller's walk.
                node.value = node.right = _convert(
                    "uint", node.value if value is None else value
                )
                return None
        if not isinstance(node, A.IdentifierNode):
            return None
        if node.name in builtins:
            return _convert("int", A.IdentifierNode(builtins[node.name][0]))
        found = output_members.get(node.name)
        if found is None:
            return None
        member = _output_member(streams[found[0]].output, found[1])
        if found[2] == "uint":
            if isinstance(parent, A.UnaryOpNode) and parent.operator in ("++", "--"):
                self.refuse(f"increment of {node.name}", "builtin-update")
            return _convert("int", member)
        return member

    def thread_arguments(self, reachable, needs, tokens):
        for function in reachable:
            for _p, _f, _k, node in slots(function.body):
                if not isinstance(node, A.FunctionCallNode):
                    continue
                name = call_name(node)
                if name not in self.functions or name == self.entry.name:
                    continue
                needed = needs.get(name) or set()
                extra = [
                    A.IdentifierNode(name)
                    for name, _type, _qualifiers, key in tokens
                    if key in needed
                ]
                if extra:
                    # ``args`` aliases ``arguments`` on call nodes.
                    node.arguments = node.args = list(node.arguments or []) + extra

    def drop_interface_declarations(self, inputs, outputs):
        gathered = {
            id(variable)
            for variable in [
                *inputs.values(),
                *outputs.values(),
                *getattr(self, "declared_builtins", ()),
            ]
        }
        self.stage.local_variables = [
            variable
            for variable in getattr(self.stage, "local_variables", None) or []
            if id(variable) not in gathered
        ]
        self.program.global_variables = [
            variable
            for variable in getattr(self.program, "global_variables", None) or []
            if id(variable) not in gathered
        ]
        self.program.structs = [
            struct
            for struct in self.program.structs
            if not _is_per_vertex_block(struct)
        ]


def _buffer_order(member):
    """The order of a vertex's members in the buffer that Metal output reads them from, the one of its tessellation
    kernels: by location, then the point size and the position."""
    location = explicit_location(member)
    if location is not None:
        return 0, location
    names = {str(attribute.name) for attribute in member.attributes or []}
    return 1, "gl_PointSize" not in names, "gl_Position" not in names


def _is_void(type_node):
    if type_node is None:
        return True
    return str(getattr(type_node, "name", type_node)) == "void"


_LOWERED_BUILTINS = frozenset(
    {*_OUTPUT_BUILTINS, *_PARAMETER_BUILTINS, *_REFUSED_BUILTINS}
)


def _is_declared_builtin(variable):
    """Whether ``variable`` declares one of the built-ins this pass lowers, as a stage variable with its semantic.

    GLSL reserves the ``gl_`` names (GLSL 4.60 section 3.7), so only a built-in carries one; a varying has a location.
    """
    if getattr(variable, "name", None) not in _LOWERED_BUILTINS:
        return False
    return not any(
        str(getattr(attribute, "name", "")).lower() == "location"
        for attribute in getattr(variable, "attributes", None) or []
    )


def _direction(variable):
    for attribute in getattr(variable, "attributes", None) or []:
        name = str(getattr(attribute, "name", "")).lower()
        if name in ("input", "output"):
            return name
    qualifiers = {str(q).lower() for q in getattr(variable, "qualifiers", None) or []}
    if "in" in qualifiers:
        return "input"
    if "out" in qualifiers:
        return "output"
    return None


def _identifier_names(body):
    return {
        node.name
        for _p, _f, _k, node in slots(body)
        if isinstance(node, A.IdentifierNode)
    }


def _attribute_names(node):
    return {
        str(getattr(attribute, "name", ""))
        for attribute in getattr(node, "attributes", None) or []
    }


def _attribute_argument_names(node, attribute_name):
    for attribute in getattr(node, "attributes", None) or []:
        if str(getattr(attribute, "name", "")) == attribute_name:
            return {
                str(getattr(argument, "name", getattr(argument, "value", argument)))
                for argument in getattr(attribute, "arguments", None) or []
            }
    return set()


def _interface_block_names(struct):
    """Names a GLSL interface block is reached through: its instance, else its members; ``None`` for other structs."""
    if "glsl_interface_block" not in _attribute_names(struct) or _is_per_vertex_block(
        struct
    ):
        return None
    instance = _attribute_argument_names(struct, "glsl_interface_instance")
    if instance:
        return instance
    return {member.name for member in getattr(struct, "members", None) or []}


def _is_per_vertex_block(struct):
    """A ``gl_PerVertex`` redeclaration, whose members are the built-ins the rewrite carries or refuses."""
    if getattr(struct, "name", None) != "gl_PerVertex":
        return False
    if "glsl_interface_block" not in _attribute_names(struct):
        return False
    names = {member.name for member in getattr(struct, "members", None) or []}
    return names <= _PER_VERTEX_BLOCK_MEMBERS


def _is_gl_in(node):
    return (
        isinstance(node, A.ArrayAccessNode)
        and isinstance(node.array_expr, A.IdentifierNode)
        and node.array_expr.name == "gl_in"
    )


def _is_length_call(node, names):
    if not isinstance(node, A.FunctionCallNode) or node.arguments:
        return False
    function = getattr(node, "function", None)
    return (
        isinstance(function, A.MemberAccessNode)
        and function.member == "length"
        and isinstance(function.object_expr, A.IdentifierNode)
        and function.object_expr.name in names
    )


def _unique(preferred, taken):
    name, index = preferred, 1
    while name in taken:
        index += 1
        name = f"{preferred}{index}"
    taken.add(name)
    return name


def _member(name, type_node, variable, *, interpolation):
    attributes = []
    for attribute in getattr(variable, "attributes", None) or []:
        attribute_name = str(getattr(attribute, "name", "")).lower()
        if attribute_name in _DROPPED_ATTRIBUTES:
            continue
        if attribute_name in _INTERPOLATION and not interpolation:
            continue
        attributes.append(
            A.AttributeNode(attribute.name, list(attribute.arguments or []))
        )
    if interpolation:
        present = {str(attribute.name).lower() for attribute in attributes}
        attributes += [
            A.AttributeNode(str(qualifier).lower())
            for qualifier in getattr(variable, "qualifiers", None) or []
            if str(qualifier).lower() in _INTERPOLATION
            and str(qualifier).lower() not in present
        ]
    member = A.StructMemberNode(name, type_node, attributes=attributes)
    member.source_location = getattr(variable, "source_location", None)
    return member


def _input_member(input_name, member):
    def source(index):
        return A.MemberAccessNode(
            A.ArrayAccessNode(A.IdentifierNode(input_name), index), member
        )

    return source


def _output_member(output_name, member):
    return A.MemberAccessNode(A.IdentifierNode(output_name), member)


def _convert(type_name, value):
    return A.FunctionCallNode(A.IdentifierNode(type_name), [value])
