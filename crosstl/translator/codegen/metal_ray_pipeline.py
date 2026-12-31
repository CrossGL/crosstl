"""Ray tracing pipelines on Metal: shader tables, payloads and hit shaders written with Metal's function tables.

DXR and Vulkan run a closest-hit or miss shader for each trace, picked from a shader binding table. Metal's
``intersector<>::intersect`` returns the hit to its caller and has no such table, but it has what one needs: the kernel
can call a ``[[visible]]`` function out of a ``visible_function_table``, and intersection functions, picked by the
instance and the geometry, decide about candidate hits (Metal Shading Language Specification 5.1.4, 5.1.6 and 6.18).
:func:`lower_metal_ray_pipeline` writes the stages of a program in that form:

* **ray generation**: a kernel over the launch grid, as before. ``TraceRay`` calls ``crossgl_trace_ray``, which
  intersects the scene and calls the closest-hit or the miss function of the record that Vulkan's rules give:
  ``instance offset + geometry * stride + offset`` and the miss index. ``CallShader`` calls a callable function.
* **closest hit, miss, callable**: a ``[[visible]]`` function. All have one signature,
  ``void(thread void*, thread const CrossGLRayState&, constant CrossGLShaderRecord&)``: the caller's payload or
  callable data, the ray and its hit, and the shader record. They can trace and call themselves.
* **any hit** and **intersection**: ``[[intersection(triangle, ...)]]`` and ``[[intersection(bounding_box, ...)]]``
  functions. The payload and the reported attributes travel in Metal's ray payload, ``CrossGLRayPayload``.
  ``IgnoreHit`` and ``AcceptHitAndEndSearch`` become the function's result, ``ReportHit`` keeps the closest distance.

What the host does (the text of the structures is the same in every stage):

* it fills one ``CrossGLRayPipeline`` argument buffer and binds it to the kernel. ``shaders`` holds the visible
  functions. The record arrays take the place of the shader binding table: ``shader`` is an index into ``shaders``,
  ``0xffffffff`` where a hit group has no shader. ``instance_record_offsets`` holds one value for each instance, its
  offset in ``hit_records``;
* a visible function has no bindings of its own (MSL 5.1.4), so a stage reads the buffers, textures and samplers of its
  program from the structure ``CrossGLRayResources``, an argument buffer that ``resources`` points to. For any-hit
  and intersection functions it is ``intersection_resources``, since they share the hit group's record. ``data`` is
  what the shader reads as its ``shaderRecordEXT`` block. The kernel takes such a block as an ordinary buffer;
* ``intersection_functions`` is null if the pipeline has neither any-hit nor intersection functions. Else it points to
  one table for each record offset that the shaders trace with. Metal adds the instance's and the geometry's
  ``intersectionFunctionTableOffset``;
* instances give their Vulkan custom index as Metal's user id. The scene is an instance acceleration structure;
* a geometry whose hit shaders read the triangle's corners (``gl_HitTriangleVertexPositionsEXT``) has them in its
  primitive data: the data of each triangle starts with three ``packed_float3``.

``CROSSGL_MAX_RAY_PAYLOAD_SIZE`` (128 bytes unless the host defines it) is Vulkan's ``maxPipelineRayPayloadSize``. It
bounds the payloads that reach intersection functions, and every shader of the pipeline is compiled with one value.

Metal calls one function for a candidate, so an intersection function does not run the any-hit shader of its hit group.
A program that declares Metal function tables of its own keeps them, and nothing here applies to it.
"""

from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import dataclass, field

from .. import ast as A
from ..semantics.dxr_ray_interfaces import defined_function_names
from ..semantics.hlsl_ray_interfaces import _attribute_names, _transform, _walk
from ..semantics.hub_types import TypeScope, call_name
from ..semantics.metal_ray_dispatch import returns_nothing, uses_metal_ray_pipeline
from ..semantics.shader_records import (
    _normalized,
    is_shader_record_buffer,
    shader_record_memory_layout,
)
from .metal_hit_objects import MetalHitObjects
from .metal_ray_flags import constant_ray_flags, invalid_ray_flags_reason
from .metal_ray_pipeline_support import (
    INTERSECTION_TAGS,
    PIPELINE_STRUCT,
    STATE_STRUCT,
    metal_ray_pipeline_support,
)
from .stage_utils import collect_stage_entry_records

__all__ = [
    "MetalRayPipelineMixin",
    "is_native_ray_struct",
    "lower_metal_ray_pipeline",
    "ray_shader_plan",
]

PLAN_ANNOTATION = "metal_ray_shader"
NATIVE_ANNOTATION = "metal_ray_pipeline_native"
HELPERS_ANNOTATION = "metal_ray_pipeline_helpers"
_STATE = "crossgl_ray"
_INCOMING = "crossgl_incoming"
_PIPELINE = "crossgl_ray_pipeline"
_RECORD = "crossgl_record"
_CARRIED = "crossgl_carried"
_RESOURCES = "crossgl_resources"
RESOURCES_STRUCT = "CrossGLRayResources"
_INTERSECTION = "ray_intersection"
_ANY_HIT = "ray_any_hit"
_VISIBLE = frozenset({"ray_closest_hit", "ray_miss", "ray_callable"})
_STAGES = _VISIBLE | {"ray_generation", _ANY_HIT, _INTERSECTION}
_VISIBLE_NAMES = {
    "ray_closest_hit": "closesthit",
    "ray_miss": "miss",
    "ray_callable": "callable",
    "ray_any_hit": "anyhit",
    "ray_intersection": "intersection",
}
_ROLES = {
    "payload": "payload",
    "callable_data": "payload",
    "hit_attribute": "attributes",
}
# DXR intrinsic -> the member of CrossGLRayState that holds its value.
_STATE_MEMBERS = {
    "DispatchRaysIndex": "launch_id",
    "DispatchRaysDimensions": "launch_size",
    "WorldRayOrigin": "origin",
    "WorldRayDirection": "direction",
    "RayTMin": "min_distance",
    "RayTCurrent": "distance",
    "RayFlags": "flags",
    "HitKind": "hit_kind",
    "InstanceIndex": "instance_index",
    "InstanceID": "instance_id",
    "PrimitiveIndex": "primitive_index",
    "GeometryIndex": "geometry_index",
    "ObjectToWorld": "object_to_world",
    "ObjectToWorld3x4": "object_to_world",
    "WorldToObject": "world_to_object",
    "WorldToObject3x4": "world_to_object",
}
# Metal's attribute of an entry point parameter -> the member of CrossGLRayState that holds its value.
_STATE_SEMANTICS = {
    "min_distance": "min_distance",
    "max_distance": "distance",
    "primitive_id": "primitive_index",
    "geometry_id": "geometry_index",
    "instance_id": "instance_index",
    "user_instance_id": "instance_id",
}
_STATE_VARIABLES = {
    "gl_CullMaskEXT": "mask",
    "gl_HitTriangleVertexPositionsEXT": "vertex_positions",
}
_TRANSPOSED_MEMBERS = {
    "ObjectToWorld4x3": "object_to_world",
    "WorldToObject4x3": "world_to_object",
}
# The ray in object space: the fourth component that the world-space value takes.
_OBJECT_SPACE = {
    "ObjectRayOrigin": ("origin", 1.0),
    "ObjectRayDirection": ("direction", 0.0),
}
# The stages that may use each operation (DirectX Raytracing specification, "Shader intrinsics"; GL_EXT_ray_tracing).
_ALLOWED_STAGES = {
    "TraceRay": ("ray_generation", "ray_closest_hit", "ray_miss"),
    "CallShader": ("ray_generation", "ray_closest_hit", "ray_miss", "ray_callable"),
    "ReportHit": (_INTERSECTION,),
    "IgnoreHit": (_ANY_HIT,),
    "AcceptHitAndEndSearch": (_ANY_HIT,),
}
# The functions that need the pipeline's tables.
_CALLERS = frozenset(
    {
        "crossgl_trace_ray",
        "crossgl_trace_hit",
        "crossgl_make_miss",
        "crossgl_call_shader",
    }
)
_DECLARED = """
shader CrossGLRayPipelineTypes {
    struct CrossGLRayState {
        uvec3 launch_id;
        uvec3 launch_size;
        vec3 origin;
        vec3 direction;
        float min_distance;
        float distance;
        uint flags;
        uint mask;
        uint record_offset;
        uint record_stride;
        uint hit_kind;
        uint instance_index;
        uint instance_id;
        uint primitive_index;
        uint geometry_index;
        vec3 vertex_positions[3];
        bool reported;
        vec4 attributes[2];
        mat4x3 object_to_world;
        mat4x3 world_to_object;
    };
    struct CrossGLHitObject { CrossGLRayState state; uint kind; uint record; };
    struct CrossGLRayPipeline { uint shaders; };
    struct CrossGLAnyHit { bool accept; bool continue_search; };
    struct CrossGLReportedHit { bool accept; float distance; };
}
"""
_CANDIDATE_PARAMETERS = (
    "uint crossgl_instance_index [[instance_id]]",
    "uint crossgl_instance_id [[user_instance_id]]",
    "uint crossgl_primitive_index [[primitive_id]]",
    "uint crossgl_geometry_index [[geometry_id]]",
    "float4x3 crossgl_object_to_world [[object_to_world_transform]]",
    "float4x3 crossgl_world_to_object [[world_to_object_transform]]",
    f"ray_data CrossGLRayPayload& {_CARRIED} [[payload]]",
)
_CANDIDATE_STATE = (
    f"{STATE_STRUCT} {_INCOMING} = {_CARRIED}.state;",
    f"{_INCOMING}.instance_index = crossgl_instance_index;",
    f"{_INCOMING}.instance_id = crossgl_instance_id;",
    f"{_INCOMING}.primitive_index = crossgl_primitive_index;",
    f"{_INCOMING}.geometry_index = crossgl_geometry_index;",
    f"{_INCOMING}.object_to_world = crossgl_object_to_world;",
    f"{_INCOMING}.world_to_object = crossgl_world_to_object;",
)
_ANY_HIT_PARAMETERS = (
    "float crossgl_distance [[distance]]",
    "float2 crossgl_barycentrics [[barycentric_coord]]",
    "bool crossgl_front_facing [[front_facing]]",
)
_ANY_HIT_STATE = (
    f"{_INCOMING}.distance = crossgl_distance;",
    f"{_INCOMING}.hit_kind = crossgl_front_facing ? 254u : 255u;",
    f"{_INCOMING}.attributes[0] = float4(crossgl_barycentrics, 0.0f, 0.0f);",
)
_POSITIONS = "vertex_positions"
_POSITION_PARAMETER = (
    f"const device packed_float3* crossgl_{_POSITIONS} [[primitive_data]]"
)
_INTERSECTION_PARAMETERS = ("float crossgl_max_distance [[max_distance]]",)
_INTERSECTION_STATE = (
    f"{_INCOMING}.distance = crossgl_max_distance;",
    f"{_INCOMING}.reported = false;",
)


@dataclass
class RayShaderPlan:
    """How the entry point of a hit, miss, callable or intersection stage is written."""

    stage: str
    # The entry's own parameters: (name, type) of the payload or callable data, and of the hit attributes.
    payload: tuple | None = None
    attributes: tuple | None = None
    # Parameters that hold a value of the ray or the candidate: (name, type, member of CrossGLRayState).
    values: list = field(default_factory=list)
    # The shaderRecordEXT blocks of the program.
    records: frozenset = field(default_factory=frozenset)
    # Whether the stage reads the corners of the hit triangle.
    reads_corners: bool = False
    # The locals that name the resources, the payload and the attributes: (name, declaration).
    bindings: list = field(default_factory=list)


def ray_shader_plan(func):
    """The :class:`RayShaderPlan` of an entry point that this module writes, else None."""
    get_annotation = getattr(func, "get_annotation", None)
    return get_annotation(PLAN_ANNOTATION) if callable(get_annotation) else None


def _identifier(name):
    return A.IdentifierNode(name)


def _call(name, *arguments):
    return A.FunctionCallNode(_identifier(name), list(arguments))


def _state(member):
    return A.MemberAccessNode(_identifier(_STATE), member)


def _statement(expression):
    return A.ExpressionStatementNode(expression)


def _assign(target, value):
    return A.AssignmentNode(target, value)


def _uint(value):
    return A.LiteralNode(value, A.PrimitiveType("uint"))


def _float(value):
    return A.LiteralNode(value, A.PrimitiveType("float"))


def _declared_structs():
    from ..lexer import Lexer
    from ..parser import Parser

    structs = Parser(Lexer(_DECLARED).get_tokens()).parse().structs
    for struct in structs:
        struct.add_annotation(NATIVE_ANNOTATION, True)
    return structs


def is_native_ray_struct(struct):
    """Whether the shared declarations of a ray tracing pipeline define ``struct``."""
    get_annotation = getattr(struct, "get_annotation", None)
    return callable(get_annotation) and bool(get_annotation(NATIVE_ANNOTATION))


def _declare_as_storage_buffer(record):
    """Declare a ``shaderRecordEXT`` block as an ordinary read-only one of the same memory layout.

    The record's bytes are what a storage buffer with the block's layout holds; only where the pointer comes from
    differs, which :meth:`MetalRayPipelineMixin.metal_ray_shader_resources` writes.
    """
    layout = shader_record_memory_layout(record)
    kept = [
        attribute
        for attribute in record.attributes or []
        if _normalized(attribute.name)
        not in {"glslbufferblock", "shaderrecordext", "shaderrecordnv", layout}
    ]
    if not any(_normalized(attribute.name) == "readonly" for attribute in kept):
        kept.append(A.AttributeNode("readonly"))
    record.attributes = [
        A.AttributeNode("glsl_buffer_block", [_identifier(layout)]),
        *kept,
    ]


class _Lowering:
    def __init__(self, program, generator):
        self.program = program
        self.generator = generator
        self.defined = defined_function_names(program)
        self.helpers = set()
        self.reported = set()
        self.hit_objects = MetalHitObjects(self, _STATE)
        self.names = {
            getattr(node, "name", None)
            for node in _walk(program)
            if isinstance(getattr(node, "name", None), str)
        }
        records = [v for v in self.variables() if is_shader_record_buffer(v)]
        self.records = frozenset(variable.name for variable in records)
        for variable in records:
            _declare_as_storage_buffer(variable)

    def variables(self):
        variables = list(self.program.global_variables or [])
        for stage in (self.program.stages or {}).values():
            variables.extend(getattr(stage, "local_variables", None) or [])
        return [v for v in variables if isinstance(v, A.VariableNode)]

    def refuse(self, reason):
        self.generator.refuse_lowering(f"ray tracing pipeline: {reason}")

    def fresh(self, base):
        name, suffix = base, 1
        while name in self.names:
            name, suffix = f"{base}_{suffix}", suffix + 1
        self.names.add(name)
        return name

    def run(self):
        entries = []
        for _id, stage, function in collect_stage_entry_records(
            self.program, None, _STAGES
        ):
            # An intersection stage that returns a value is a Metal intersection function already.
            native = stage == _INTERSECTION and not returns_nothing(function)
            self.check_operations(stage, function, native)
            if not native:
                entries.append((stage, function))
        self.reported = self.reported_types()
        writers = {
            _ANY_HIT: self.any_hit,
            _INTERSECTION: self.intersection,
            "ray_generation": self.ray_generation,
        }
        for stage, entry in entries:
            if stage == _ANY_HIT:
                self.return_verdicts(entry)
        self.hit_objects.rename_types(self.program)
        for function in self.functions():
            _transform(function, self.rewrite)
        for stage, entry in entries:
            if stage in writers:
                writers[stage](entry)
            else:
                self.visible(stage, entry)
        self.program.structs = [*(self.program.structs or []), *_declared_structs()]
        self.program.global_variables = [
            *(self.program.global_variables or []),
            A.VariableNode(_STATE, A.NamedType(STATE_STRUCT)),
        ]
        if "start" in self.helpers:
            self.program.global_variables.append(
                A.VariableNode(
                    _PIPELINE,
                    A.NamedType("ConstantBuffer", [A.NamedType(PIPELINE_STRUCT)]),
                )
            )
        self.program.add_annotation(HELPERS_ANNOTATION, frozenset(self.helpers))
        return self.program

    def reachable(self, entry):
        """``entry`` and the program's functions that it calls, directly or through others."""
        named = {}
        for function in self.functions():
            named.setdefault(function.name, []).append(function)
        found, pending = {id(entry): entry}, [entry]
        while pending:
            for node in _walk(pending.pop()):
                if not isinstance(node, A.FunctionCallNode):
                    continue
                for function in named.get(call_name(node), ()):
                    if id(function) not in found:
                        found[id(function)] = function
                        pending.append(function)
        return found.values()

    def check_operations(self, stage, entry, native):
        """Refuse an operation that the stage's shaders cannot use."""
        for function in self.reachable(entry):
            for node in _walk(function):
                operation = getattr(node, "operation", None)
                allowed = _ALLOWED_STAGES.get(operation)
                if not isinstance(node, A.RayTracingOpNode) or allowed is None:
                    continue
                if native:
                    self.refuse(
                        f"the intersection function '{entry.name}' returns its result, so it cannot call {operation}"
                    )
                elif stage not in allowed:
                    self.refuse(
                        f"{operation} is not a function of a {stage} shader ('{entry.name}'), only of "
                        f"{', '.join(allowed)}"
                    )

    def reported_types(self):
        """The names of the structures that the program's intersection shaders report."""
        types = set()
        scope = TypeScope(self.program)
        for variable in self.program.global_variables or []:
            scope.declare(variable.name, variable.var_type)
        for function in self.functions():
            scope.push()
            for node in _walk(function):
                if isinstance(node, (A.VariableNode, A.ParameterNode)):
                    declared = getattr(node, "param_type", None) or node.var_type
                    scope.declare(node.name, declared)
            for node in _walk(function):
                if (
                    isinstance(node, A.RayTracingOpNode)
                    and node.operation == "ReportHit"
                    and len(node.arguments) == 3
                ):
                    types.add(self.structure_of(node.arguments[2], scope))
            scope.pop()
        return types

    def structure_of(self, value, scope):
        """The name of the structure that the expression ``value`` has."""
        name = scope.struct_name(A.MemberAccessNode(value, ""))
        if name is None and isinstance(value, A.FunctionCallNode):
            returned = scope.functions.get(call_name(value))
            name = getattr(returned, "name", None)
        if name is None:
            self.refuse(
                "the structure that ReportHit reports is not known; report a variable of that structure"
            )
        return name

    def functions(self):
        functions = list(self.program.functions or [])
        for stage in (self.program.stages or {}).values():
            functions.extend(getattr(stage, "local_functions", None) or [])
            if getattr(stage, "entry_point", None) is not None:
                functions.append(stage.entry_point)
        return functions

    def place_before(self, entry, function):
        """Declare ``function`` where ``entry`` can call it."""
        for stage in (self.program.stages or {}).values():
            if getattr(stage, "entry_point", None) is entry:
                stage.local_functions = [*(stage.local_functions or []), function]
                return
        index = self.program.functions.index(entry)
        self.program.functions.insert(index, function)

    # Expressions.

    def rewrite(self, node):
        if isinstance(node, A.RayTracingOpNode):
            return self.operation(node)
        hit_object = self.hit_objects.rewrite(node)
        if hit_object is not None:
            return hit_object
        if isinstance(node, A.IdentifierNode) and node.name in _STATE_VARIABLES:
            return _state(_STATE_VARIABLES[node.name])
        if not isinstance(node, A.FunctionCallNode) or node.arguments:
            return None
        name = call_name(node)
        if name in self.defined:
            return None
        if name in _STATE_MEMBERS:
            return _state(_STATE_MEMBERS[name])
        if name in _TRANSPOSED_MEMBERS:
            return _call("transpose", _state(_TRANSPOSED_MEMBERS[name]))
        if name in _OBJECT_SPACE:
            member, last = _OBJECT_SPACE[name]
            return A.BinaryOpNode(
                _state("world_to_object"),
                "*",
                _call("vec4", _state(member), _float(last)),
            )
        return None

    def operation(self, node):
        arguments = list(node.arguments)
        if node.operation == "TraceRay":
            return self.trace(arguments)
        if node.operation == "CallShader" and len(arguments) == 2:
            if isinstance(arguments[1], A.LiteralNode):
                self.refuse(
                    f"CallShader names the callable data location {arguments[1].value}, which no variable declares"
                )
            self.helpers.add("call")
            return _call("crossgl_call_shader", _identifier(_STATE), *arguments)
        if node.operation == "ReportHit" and len(arguments) in {2, 3}:
            self.helpers.add("report")
            if len(arguments) == 2:
                arguments.append(_uint(0))
            return _call("crossgl_report_hit", _identifier(_STATE), *arguments)
        if node.operation in {"IgnoreHit", "AcceptHitAndEndSearch"}:
            self.refuse(
                f"{node.operation} ends an any-hit shader from inside another function, and Metal reads the decision "
                "from the result of the intersection function"
            )
        return None

    def trace(self, arguments, function="crossgl_trace_ray"):
        if len(arguments) == 11:
            ray = _call("CrossGLRay", *arguments[6:10])
            arguments = [*arguments[:6], ray, arguments[10]]
        if len(arguments) != 8:
            self.refuse(
                "TraceRay takes a scene, flags, a mask, two record operands, a miss index, a ray and a payload, not "
                f"{len(arguments)} operands"
            )
            return None
        if isinstance(arguments[7], A.LiteralNode):
            self.refuse(
                f"TraceRay names the payload location {arguments[7].value}, which no variable declares"
            )
        flags = constant_ray_flags(arguments[1], self.generator.literal_int_constants)
        reason = invalid_ray_flags_reason(flags) if flags is not None else None
        if reason is not None:
            self.refuse(f"TraceRay flags: {reason}")
        self.helpers.update({"find_hit", function.replace("crossgl_", "")})
        return _call(function, _identifier(_STATE), *arguments)

    # Entry points.

    def plan(self, stage, entry):
        self.generator.validate_metal_ray_hit_attribute_parameters(entry, stage)
        plan = RayShaderPlan(stage, records=self.records)
        for parameter in entry.parameters or []:
            member = _STATE_SEMANTICS.get(
                getattr(parameter, "semantic", None) or ""
            ) or next(
                (
                    _STATE_SEMANTICS[name]
                    for name in _attribute_names(parameter)
                    if name in _STATE_SEMANTICS
                ),
                None,
            )
            if member is not None:
                plan.values.append((parameter.name, parameter.param_type, member))
                continue
            role = _ROLES.get(self.generator.metal_ray_semantic_role(parameter, stage))
            if role is None or getattr(plan, role) is not None:
                self.refuse(
                    f"parameter '{parameter.name}' of the {stage} entry point '{entry.name}' is neither its payload "
                    "nor its hit attributes"
                )
                continue
            setattr(
                plan,
                role,
                (parameter.name, parameter.param_type),
            )
        if plan.attributes is not None:
            self.helpers.add("attributes")
        return plan

    def visible(self, stage, entry):
        plan = self.plan(stage, entry)
        entry.parameters = []
        entry.body.statements.insert(
            0, _assign(_identifier(_STATE), _identifier(_INCOMING))
        )
        entry.add_annotation(PLAN_ANNOTATION, plan)

    def ray_generation(self, entry):
        nodes = [node for f in self.reachable(entry) for node in _walk(f)]
        if not any(
            isinstance(node, A.IdentifierNode) and node.name == _STATE for node in nodes
        ):
            return
        prologue = [
            _assign(_state("launch_id"), _identifier("gl_GlobalInvocationID")),
            _assign(_state("launch_size"), _identifier("gl_LaunchSizeEXT")),
        ]
        if any(
            isinstance(node, A.FunctionCallNode) and call_name(node) in _CALLERS
            for node in nodes
        ):
            start = _call(
                "crossgl_start_rays", _identifier(_STATE), _identifier(_PIPELINE)
            )
            prologue.insert(0, _statement(start))
            self.helpers.add("start")
        entry.body.statements[:0] = prologue

    def return_verdicts(self, entry):
        """Return 0 from an any-hit shader that ignores the hit, 1 if it accepts it and 2 if it also ends the search."""
        verdicts = {"IgnoreHit": 0, "AcceptHitAndEndSearch": 2}

        def visit(node):
            if isinstance(node, A.ReturnNode):
                return A.ReturnNode(_uint(1))
            operation = getattr(getattr(node, "expression", None), "operation", None)
            if isinstance(node, A.ExpressionStatementNode) and operation in verdicts:
                return A.ReturnNode(_uint(verdicts[operation]))
            return None

        _transform(entry.body, visit)
        entry.body.statements.append(A.ReturnNode(_uint(1)))

    def split(self, entry, suffix, return_type):
        """Move the entry's body to a function of its own, which takes the entry's parameters."""
        body = A.FunctionNode(
            self.fresh(f"{entry.name}_{suffix}"),
            return_type,
            [
                A.ParameterNode(
                    parameter.name,
                    parameter.param_type,
                    qualifiers=list(parameter.qualifiers or []),
                )
                for parameter in entry.parameters or []
            ],
            entry.body,
        )
        self.place_before(entry, body)
        return body

    def any_hit(self, entry):
        plan = self.plan(_ANY_HIT, entry)
        attributes = getattr(plan.attributes and plan.attributes[1], "name", None)
        if attributes in self.reported:
            self.refuse(
                f"the any-hit shader '{entry.name}' decides about hits that an intersection shader reports "
                f"('{attributes}'), and Metal calls one function for a candidate, not both"
            )
        plan.reads_corners = any(
            isinstance(node, A.MemberAccessNode) and node.member == _POSITIONS
            for function in self.reachable(entry)
            for node in _walk(function)
        )
        shader = self.split(entry, "decision", A.PrimitiveType("uint"))
        statements = [_assign(_identifier(_STATE), _identifier(_INCOMING))]
        verdict = self.fresh("crossgl_decision")
        statements.append(
            A.VariableNode(
                verdict,
                A.PrimitiveType("uint"),
                _call(shader.name, *(_identifier(p.name) for p in shader.parameters)),
            )
        )
        if plan.payload is not None:
            self.helpers.add("any_hit")
            statements.append(
                _statement(
                    _call(
                        "crossgl_write_payload",
                        _identifier(_CARRIED),
                        _identifier(plan.payload[0]),
                    )
                )
            )
        hit = self.fresh("crossgl_hit")
        statements.append(A.VariableNode(hit, A.NamedType("CrossGLAnyHit")))
        for member, operator, value in (
            ("accept", "!=", 0),
            ("continue_search", "!=", 2),
        ):
            statements.append(
                _assign(
                    A.MemberAccessNode(_identifier(hit), member),
                    A.BinaryOpNode(_identifier(verdict), operator, _uint(value)),
                )
            )
        statements.append(A.ReturnNode(_identifier(hit)))
        self.finish_candidate(entry, statements, "CrossGLAnyHit", plan)

    def intersection(self, entry):
        plan = self.plan(_INTERSECTION, entry)
        self.helpers.add("report")
        if "triangle" in _attribute_names(entry):
            self.refuse(
                f"the intersection stage '{entry.name}' returns nothing, and Metal asks a triangle's intersection "
                "function for a bool: an any-hit stage decides about a triangle"
            )
        shader = self.split(entry, "report", A.PrimitiveType("void"))
        self.finish_candidate(
            entry,
            [
                _assign(_identifier(_STATE), _identifier(_INCOMING)),
                _statement(
                    _call(
                        shader.name, *(_identifier(p.name) for p in shader.parameters)
                    )
                ),
                A.ReturnNode(
                    _call(
                        "crossgl_reported_hit",
                        _identifier(_CARRIED),
                        _identifier(_STATE),
                    )
                ),
            ],
            "CrossGLReportedHit",
            plan,
        )

    def finish_candidate(self, entry, statements, result, plan):
        self.helpers.add("record")
        entry.parameters = []
        entry.body = A.BlockNode(statements)
        entry.return_type = A.NamedType(result)
        entry.add_annotation(PLAN_ANNOTATION, plan)


def lower_metal_ray_pipeline(program, generator):
    """``program`` with its ray tracing stages in the form this module describes; other programs as they are."""
    if not uses_metal_ray_pipeline(program):
        return program
    return _Lowering(deepcopy(program), generator).run()


_ATTRIBUTE = re.compile(r"\s*\[\[.*\]\]\s*$", re.S)
_DECLARATOR = re.compile(
    r"^(?P<type>.*?[\s*&>])(?P<name>\w+)(?P<extent>(?:\[[^\]]*\])*)$", re.S
)


class MetalRayPipelineMixin:
    """Members of ``MetalCodeGen`` that write the entry points of a ray tracing pipeline."""

    def metal_ray_pipeline_declarations(self, ast):
        """The declarations that the program's ray tracing stages share, or nothing."""
        self.metal_ray_resource_structures = {}
        get_annotation = getattr(ast, "get_annotation", None)
        helpers = (
            get_annotation(HELPERS_ANNOTATION) if callable(get_annotation) else None
        )
        return "" if helpers is None else metal_ray_pipeline_support(helpers)

    def metal_ray_shader_signature(self, func, plan, function_name, return_type):
        """``(declarations, signature, body preamble)`` of the planned entry point ``func``."""
        members, resources = self.metal_ray_shader_resources(plan)
        structures, bindings = "", []
        if members:
            name, structures = self.metal_ray_resource_structure(members, function_name)
            pointer = (
                "resources" if plan.stage in _VISIBLE else "intersection_resources"
            )
            bindings.append(
                (
                    _RESOURCES,
                    f"constant {name}& {_RESOURCES} = *static_cast<constant {name}*>({_RECORD}.{pointer});",
                )
            )
        bindings.extend(resources)
        types = {}
        for part in (plan.payload, plan.attributes):
            if part is not None:
                type_name = self.type_name_string(part[1])
                self.local_variable_types[part[0]] = type_name
                types[part[0]] = self.map_type(type_name)
        for name, type_node, member in plan.values:
            type_name = self.type_name_string(type_node)
            self.local_variable_types[name] = type_name
            bindings.append(
                (name, f"{self.map_type(type_name)} {name} = {_INCOMING}.{member};")
            )
        if plan.attributes is not None:
            name = plan.attributes[0]
            bindings.append(
                (
                    name,
                    f"{types[name]} {name} = crossgl_hit_attributes<{types[name]}>({_INCOMING});",
                )
            )
        if plan.stage in _VISIBLE:
            if plan.payload is not None:
                name = plan.payload[0]
                bindings.insert(
                    0,
                    (
                        name,
                        f"thread {types[name]}& {name} = *static_cast<thread {types[name]}*>(crossgl_data);",
                    ),
                )
            signature = (
                f"[[visible]] {return_type} {function_name}(thread void* crossgl_data, "
                f"thread const {STATE_STRUCT}& {_INCOMING}, constant CrossGLShaderRecord& {_RECORD})"
            )
            plan.bindings = bindings
            return structures, signature, [text for _name, text in bindings]
        triangle = plan.stage == _ANY_HIT
        parameters = ", ".join(
            (
                *(_ANY_HIT_PARAMETERS if triangle else _INTERSECTION_PARAMETERS),
                *((_POSITION_PARAMETER,) if plan.reads_corners else ()),
                *_CANDIDATE_PARAMETERS,
            )
        )
        preamble = [
            *_CANDIDATE_STATE,
            *(_ANY_HIT_STATE if triangle else _INTERSECTION_STATE),
        ]
        if plan.reads_corners:
            preamble.append(f"{_INCOMING}.{_POSITIONS} = crossgl_{_POSITIONS};")
        if plan.payload is not None:
            name = plan.payload[0]
            preamble.append(
                f"{types[name]} {name} = crossgl_read_payload<{types[name]}>({_CARRIED});"
            )
        bindings.insert(
            0,
            (
                _RECORD,
                f"constant CrossGLShaderRecord& {_RECORD} = crossgl_hit_record({_INCOMING});",
            ),
        )
        primitive = "triangle" if triangle else "bounding_box"
        signature = f"[[intersection({primitive}, {INTERSECTION_TAGS})]] {return_type} {function_name}({parameters})"
        plan.bindings = bindings
        return structures, signature, preamble + [text for _name, text in bindings]

    def metal_ray_resource_structure(self, members, function_name):
        """``(name, declaration)`` of the structure with ``members``; stages with the same resources share one."""
        name = self.metal_ray_resource_structures.get(members)
        if name is not None:
            return name, ""
        name = (
            f"{function_name}_Resources"
            if self.metal_ray_resource_structures
            else RESOURCES_STRUCT
        )
        self.metal_ray_resource_structures[members] = name
        lines = "".join(f"    {member};\n" for member in members)
        return name, f"struct {name} {{\n{lines}}};\n"

    def metal_ray_shader_resources(self, plan):
        """``(members, bindings)``: what a ray shader's resource structure holds, and the locals that name it.

        The members are the parameters that a kernel of the program would take, all of them, so the stages of one
        program share one structure as they share DXR's global root signature.
        """
        arrays = self.metal_entry_buffer_array_declarations
        parameters = self.append_global_resource_parameters("")
        members, bindings = [], []
        for parameter in split_metal_parameters(parameters):
            declaration = _ATTRIBUTE.sub("", parameter).strip()
            match = _DECLARATOR.match(declaration)
            if match is None:
                self.refuse_lowering(
                    f"ray tracing pipeline: a {plan.stage} function cannot take the resource '{declaration}' from "
                    "its record"
                )
                continue
            type_text = match["type"].strip()
            name, extent = match["name"], match["extent"]
            if name == _PIPELINE:
                continue
            if name in plan.records:
                pointer = type_text.rstrip("&* ") + "*"
                value = f"static_cast<{pointer}>({_RECORD}.data)"
                if type_text.endswith("&"):
                    value = f"*{value}"
                bindings.append((name, f"{declaration} = {value};"))
            elif type_text.endswith("&"):
                members.append(f"{type_text[:-1].rstrip()}* {name}")
                bindings.append((name, f"{declaration} = *{_RESOURCES}.{name};"))
            elif extent:
                members.append(declaration)
                bindings.append((name, f"constant auto& {name} = {_RESOURCES}.{name};"))
            else:
                members.append(declaration)
                bindings.append((name, f"{declaration} = {_RESOURCES}.{name};"))
        for declaration in arrays:
            bindings.append(
                (declaration.partition(" = ")[0].rpartition(" ")[2], declaration)
            )
        arrays.clear()
        return tuple(members), bindings

    def drop_unused_ray_bindings(self, func, code):
        """``code`` of the entry point ``func`` without the locals of a ray shader's preamble that nothing reads."""
        plan = ray_shader_plan(func)
        for name, declaration in reversed(plan.bindings if plan is not None else ()):
            before, found, after = code.partition(f"    {declaration}\n")
            if found and not re.search(rf"\b{re.escape(name)}\b", after):
                code = before + after
        return code


def split_metal_parameters(text):
    """The parameters of a rendered parameter list, split at the commas outside brackets."""
    parts, depth, start = [], 0, 0
    for index, character in enumerate(text):
        if character in "(<[{":
            depth += 1
        elif character in ")>]}":
            depth -= 1
        elif character == "," and depth == 0:
            parts.append(text[start:index])
            start = index + 1
    parts.append(text[start:])
    return [part.strip() for part in parts if part.strip()]
