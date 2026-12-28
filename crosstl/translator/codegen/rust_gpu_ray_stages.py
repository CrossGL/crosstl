"""Ray tracing pipeline entry points for rust-gpu (SPV_KHR_ray_tracing), written from CrossGL's DXR form of them.

CrossGL writes a ray tracing stage the way DXR 1.0 does (:mod:`crosstl.translator.semantics.hlsl_ray_interfaces`):
the incoming payload, the hit attributes and the incoming callable data are entry parameters marked ``@payload``,
``@hit_attribute`` and ``@callable_data``, and ``TraceRay(as, flags, mask, offset, stride, miss, ray, payload)``,
``CallShader(index, data)`` and ``ReportHit(t, kind, attributes)`` take a value of the payload, callable data or
attribute structure::

    ray_closest_hit {
        void main(Payload payload @ payload, BuiltInTriangleIntersectionAttributes attributes @ hit_attribute) {
            payload.color = vec4(attributes.barycentrics, 0.0, 1.0);
        }
    }

rust-gpu (0.11) declares each of those values as an entry-point parameter in its SPIR-V storage class
(rustc_codegen_spirv/src/symbols.rs, ``STORAGE_CLASSES``): ``#[spirv(incoming_ray_payload)] payload: &mut Payload``,
``#[spirv(hit_attribute)] attributes: &mut Vec2``, ``#[spirv(incoming_callable_data)]``, and, for the values a
stage hands on, ``#[spirv(ray_payload)]`` and ``#[spirv(callable_data)]``; ``AccelerationStructure::trace_ray``,
``spirv_std::arch::execute_callable``, ``report_intersection``, ``ignore_intersection`` and ``terminate_ray`` are the
instructions. :func:`lower_rust_ray_stages` therefore rewrites each ray stage entry before it is written:

- each ``@payload``, ``@hit_attribute`` and ``@callable_data`` parameter becomes an entry-parameter record
  (:mod:`.rust_gpu_geometry`'s ``&mut T`` stage outputs) under its own name, in the storage class of its role;
  DXR's ``BuiltInTriangleIntersectionAttributes`` is the ``Vec2`` of barycentrics the hit attribute variable of a
  triangle hit holds, so ``attributes.barycentrics`` reads the record itself;
- the local a stage passes to ``TraceRay``, ``CallShader`` or ``ReportHit`` becomes the record of a ``ray_payload``,
  ``callable_data`` or ``hit_attribute`` parameter, and its declaration an assignment of its initializer, if any.
  DXR copies such a local in and out of the call; SPIR-V passes the variable itself, which every read and write of
  the local then is;
- a module-scope variable of GLSL's form (``Payload payload @location(0) @rayPayloadEXT;`` and the other
  GL_EXT_ray_tracing storage qualifiers) becomes the record of its storage class, and the location that ``TraceRay``
  or ``CallShader`` names becomes the variable declared there (:func:`_module_variables`);
- a ``shaderRecordEXT`` buffer block becomes a ``#[spirv(shader_record_buffer)]`` entry parameter
  (:func:`_shader_record_records`).

:func:`generate_rust_ray_call` writes the calls: ``TraceRay`` reads the ``RayDesc`` fields in its operand order, or
takes GLSL's separate origin, minimum, direction and maximum,
``CallShader`` uses ``execute_callable`` for a literal index and emits its ``OpExecuteCallableKHR`` instruction for
a run-time index. Incoming ray payloads are copied into and out of a callable data variable. ``ReportHit`` and
``reportIntersectionEXT`` report the stage's hit attribute variable, and ``IgnoreHit``/``ignoreIntersectionEXT`` and
``AcceptHitAndEndSearch``/``terminateRayEXT`` end the any-hit invocation.

Refused, with the value named: a ray stage written as a stage-qualified function, an entry parameter of another
kind or in a stage that has no such storage class (an intersection stage receives no payload), a payload, callable
data or attribute argument that is neither such a parameter nor a local declared once in the entry, a second hit
attribute variable, incompatible storage classes, a shader index of unknown or non-32-bit integer type,
a call in a stage that cannot make it, an entry parameter name two ray stages give different
records, and every ray state intrinsic (``DispatchRaysIndex()``, ``WorldRayOrigin()``, ...), which these entry
points do not bind yet.
"""

from __future__ import annotations

from ..ast import (
    AssignmentNode,
    CommaExpressionNode,
    FunctionCallNode,
    IdentifierNode,
    LiteralNode,
    MemberAccessNode,
    PrimitiveType,
    RayTracingOpNode,
    VariableNode,
    VectorType,
)
from ..semantics.declaration_scopes import FreshNames
from ..semantics.rewrite import child_slots, get_child, is_pure, set_child
from ..semantics.shader_records import (
    is_shader_record_buffer,
    shader_record_memory_layout,
)
from ..semantics.stage_varyings import explicit_location, literal_int
from .rust_gpu_geometry import STAGE_OUTPUT_KIND
from .rust_gpu_interface import BUILTIN_INPUT_KIND, workgroup_type_name
from .rust_gpu_layouts import STD140, STD430, layout_mismatch
from .rust_gpu_subset import generator_stage_name

__all__ = [
    "RAY_STAGES",
    "generate_rust_ray_call",
    "lower_rust_ray_stages",
    "rust_ray_stage_attribute",
]

# CrossGL ray stage -> rust-gpu execution model attribute.
RAY_STAGES = {
    "ray_generation": "ray_generation",
    "ray_closest_hit": "closest_hit",
    "ray_any_hit": "any_hit",
    "ray_miss": "miss",
    "ray_intersection": "intersection",
    "ray_callable": "callable",
}
# The names generator_stage_name gives a ray stage-qualified function.
_FUNCTION_STAGE_NAMES = frozenset(
    {"ray_generation", "closest_hit", "any_hit", "miss", "intersection", "callable"}
)
_HIT_STAGES = frozenset({"ray_closest_hit", "ray_any_hit"})
# Entry parameter role -> (storage class attribute, stages that receive it). SPV_KHR_ray_tracing: the incoming
# payload is in closest-hit, any-hit and miss shaders, hit attributes in closest-hit and any-hit shaders (written by
# intersection shaders), and incoming callable data in callable shaders.
_PARAMETER_ROLES = {
    "payload": ("incoming_ray_payload", _HIT_STAGES | {"ray_miss"}),
    "hit_attribute": ("hit_attribute", _HIT_STAGES),
    "callable_data": ("incoming_callable_data", frozenset({"ray_callable"})),
}
_TRACING_STAGES = frozenset({"ray_generation", "ray_closest_hit", "ray_miss"})
_CALLING_STAGES = _TRACING_STAGES | {"ray_callable"}
# Call -> (index of the value it hands on, storage classes it accepts, the class a promoted local takes, stages).
_HANDED_VALUES = {
    "TraceRay": (
        7,
        ("ray_payload", "incoming_ray_payload"),
        "ray_payload",
        _TRACING_STAGES,
    ),
    "CallShader": (
        1,
        ("callable_data", "incoming_callable_data"),
        "callable_data",
        _CALLING_STAGES,
    ),
    "ReportHit": (
        2,
        ("hit_attribute",),
        "hit_attribute",
        frozenset({"ray_intersection"}),
    ),
}
# GL_EXT_ray_tracing storage qualifier of a module-scope variable -> its rust-gpu storage class.
_VARIABLE_CLASSES = {
    "raypayloadext": "ray_payload",
    "raypayloadinext": "incoming_ray_payload",
    "hitattributeext": "hit_attribute",
    "callabledataext": "callable_data",
    "callabledatainext": "incoming_callable_data",
}
# GLSL's traceRayEXT has the ray as four operands, and the payload's location last.
_GLSL_TRACE_ARGUMENTS = 11
_REPORT_CALLS = frozenset({"ReportHit", "reportIntersectionEXT"})
_IGNORE_CALLS = frozenset({"IgnoreHit", "ignoreIntersectionEXT"})
_TERMINATE_CALLS = frozenset({"AcceptHitAndEndSearch", "terminateRayEXT"})
_CALL_SHADER_CALLS = frozenset({"CallShader"})
RAY_CALLS = (
    frozenset({"TraceRay", "accelerationStructureEXT"})
    | _REPORT_CALLS
    | _IGNORE_CALLS
    | _TERMINATE_CALLS
    | _CALL_SHADER_CALLS
)
# DXR ray state intrinsics (D3D12 raytracing specification, "System value intrinsics").
_RAY_STATE_INTRINSICS = frozenset(
    {
        "DispatchRaysIndex",
        "DispatchRaysDimensions",
        "WorldRayOrigin",
        "WorldRayDirection",
        "ObjectRayOrigin",
        "ObjectRayDirection",
        "RayTMin",
        "RayTCurrent",
        "RayFlags",
        "InstanceIndex",
        "InstanceID",
        "GeometryIndex",
        "PrimitiveIndex",
        "HitKind",
        "ObjectToWorld3x4",
        "ObjectToWorld4x3",
        "WorldToObject3x4",
        "WorldToObject4x3",
        "ObjectToWorld",
        "WorldToObject",
    }
)
_TRIANGLE_ATTRIBUTES = "BuiltInTriangleIntersectionAttributes"
_ALL = frozenset(RAY_STAGES)
_TRAVERSAL = frozenset({"ray_intersection", "ray_any_hit", "ray_closest_hit"})
# GL_EXT_ray_tracing built-in variable -> (rust-gpu built-in, CrossGL type, stages that have it). The stages are the
# Vulkan ones of each SPV_KHR_ray_tracing BuiltIn (VUID-LaunchIdKHR-LaunchIdKHR-04266 and the rules beside it);
# gl_HitTEXT is RayTmaxKHR, the distance of the hit being reported or accepted.
_NAMED_BUILTINS = {
    "gl_LaunchIDEXT": ("launch_id", "uvec3", _ALL),
    "gl_LaunchSizeEXT": ("launch_size", "uvec3", _ALL),
    "gl_WorldRayOriginEXT": ("world_ray_origin", "vec3", _TRAVERSAL | {"ray_miss"}),
    "gl_WorldRayDirectionEXT": (
        "world_ray_direction",
        "vec3",
        _TRAVERSAL | {"ray_miss"},
    ),
    "gl_ObjectRayOriginEXT": ("object_ray_origin", "vec3", _TRAVERSAL),
    "gl_ObjectRayDirectionEXT": ("object_ray_direction", "vec3", _TRAVERSAL),
    "gl_RayTminEXT": ("ray_tmin", "float", _TRAVERSAL | {"ray_miss"}),
    "gl_RayTmaxEXT": ("ray_tmax", "float", _TRAVERSAL | {"ray_miss"}),
    "gl_HitTEXT": ("ray_tmax", "float", _HIT_STAGES),
    "gl_IncomingRayFlagsEXT": ("incoming_ray_flags", "uint", _TRAVERSAL | {"ray_miss"}),
    "gl_HitKindEXT": ("hit_kind", "uint", _HIT_STAGES),
    "gl_PrimitiveID": ("primitive_id", "int", _TRAVERSAL),
    "gl_InstanceID": ("instance_id", "int", _TRAVERSAL),
    "gl_InstanceCustomIndexEXT": ("instance_custom_index", "int", _TRAVERSAL),
    "gl_GeometryIndexEXT": ("ray_geometry_index", "int", _TRAVERSAL),
}
_BUILTIN_ALIASES = {"gl_HitTEXT": "gl_RayTmaxEXT"}
# DXR ray state intrinsic -> the built-in variable of the same value and type.
_INTRINSIC_BUILTINS = {
    "DispatchRaysIndex": "gl_LaunchIDEXT",
    "DispatchRaysDimensions": "gl_LaunchSizeEXT",
    "WorldRayOrigin": "gl_WorldRayOriginEXT",
    "WorldRayDirection": "gl_WorldRayDirectionEXT",
    "ObjectRayOrigin": "gl_ObjectRayOriginEXT",
    "ObjectRayDirection": "gl_ObjectRayDirectionEXT",
    "RayTMin": "gl_RayTminEXT",
    "RayTCurrent": "gl_RayTmaxEXT",
    "RayFlags": "gl_IncomingRayFlagsEXT",
    "HitKind": "gl_HitKindEXT",
}
# DXR index intrinsic -> the built-in variable of the same value. The intrinsic is a uint and the variable an int.
_INDEX_INTRINSIC_BUILTINS = {
    "PrimitiveIndex": "gl_PrimitiveID",
    "InstanceIndex": "gl_InstanceID",
    "InstanceID": "gl_InstanceCustomIndexEXT",
    "GeometryIndex": "gl_GeometryIndexEXT",
}
# Entry parameter semantic (lower case) -> built-in variable.
_SEMANTIC_BUILTINS = {name.lower(): name for name in _NAMED_BUILTINS}
_SEMANTIC_BUILTINS.update(
    {
        "sv_dispatchraysindex": "gl_LaunchIDEXT",
        "sv_dispatchraysdimensions": "gl_LaunchSizeEXT",
    }
)
# GL_EXT_ray_tracing storage qualifiers an importer may keep as the semantic of a DXR-form parameter.
_ROLE_ALIASES = {
    "raypayloadinext": "payload",
    "hitattributeext": "hit_attribute",
    "callabledatainext": "callable_data",
}
_RAY_DESC_FIELDS = ("Origin", "TMin", "Direction", "TMax")


def _stage_name(stage_type):
    return str(stage_type).split(".")[-1].lower()


def _call_name(node):
    if isinstance(node, RayTracingOpNode):
        return node.operation
    if isinstance(node, FunctionCallNode):
        function = getattr(node, "function", None)
        name = getattr(function, "name", function)
        return name if isinstance(name, str) else None
    return None


def _walk(node):
    yield node
    for field, key in list(child_slots(node)):
        yield from _walk(get_child(node, field, key))


def _role(generator, parameter):
    semantic = generator.rust_stage_io_semantic(parameter)
    role = str(semantic).lower() if semantic else None
    if role in _ROLE_ALIASES:
        return _ROLE_ALIASES[role]
    return role


def _crossgl_type(type_name):
    if type_name in ("uvec3", "vec3"):
        element = "uint" if type_name == "uvec3" else "float"
        return VectorType(PrimitiveType(element), 3)
    return PrimitiveType(type_name)


def _builtin_record(name):
    builtin, type_name, _stages = _NAMED_BUILTINS[name]
    return {
        "node": VariableNode(name, _crossgl_type(type_name)),
        "type_name": type_name,
        "kind": BUILTIN_INPUT_KIND,
        "builtin": builtin,
    }


def _type_name(generator, parameter):
    return generator.type_name_string(generator.function_parameter_type(parameter))


def _record(node, type_name, attribute):
    return {
        "node": node,
        "type_name": workgroup_type_name(type_name),
        "kind": STAGE_OUTPUT_KIND,
        "attribute": attribute,
    }


class _StagePlan:
    """The entry-parameter records of one ray stage entry, keyed by name."""

    def __init__(self, generator, func, stage, variables=None):
        self.generator = generator
        self.variables = variables or {}
        self.func = func
        self.stage = stage
        self.records = {}
        self.builtins = {}
        self.renames = {}
        self.triangle_attributes = None
        self.callable_copies = {}

    def refuse(self, reason):
        self.generator.refuse_lowering(
            f"ray tracing: {self.stage} entry point '{self.func.name}': {reason}"
        )

    def _add_record(self, name, value_type, type_name, attribute):
        if attribute == "hit_attribute" and type_name == _TRIANGLE_ATTRIBUTES:
            # Both the intersection shader and the consuming hit stages bind a Vec2.
            value_type = VectorType(PrimitiveType("float"), 2)
            type_name = "vec2"
            self.triangle_attributes = name
        node = VariableNode(name, value_type)
        self.records[name] = _record(node, type_name, attribute)

    def plan_parameters(self):
        parameters = list(getattr(self.func, "parameters", None) or [])
        # The built-in parameter contracts (type, stage, one parameter per built-in) of rust_type_definitions.
        self.generator.validate_rust_stage_parameter_semantics(self.stage, parameters)
        for parameter in parameters:
            role = _role(self.generator, parameter)
            if role in _SEMANTIC_BUILTINS:
                self.plan_builtin_parameter(parameter, _SEMANTIC_BUILTINS[role])
                continue
            attribute, stages = _PARAMETER_ROLES.get(role, (None, ()))
            if attribute is None:
                self.refuse(
                    f"parameter '{parameter.name}' is neither the payload, the hit attributes nor the callable data"
                )
                continue
            if self.stage not in stages:
                self.refuse(
                    f"parameter '{parameter.name}' (@{role}): a {self.stage} entry point receives no {role}"
                )
                continue
            self._add_record(
                parameter.name,
                getattr(parameter, "param_type", None),
                _type_name(self.generator, parameter),
                attribute,
            )

    def plan_builtin_parameter(self, parameter, builtin):
        _name, type_name, stages = _NAMED_BUILTINS[builtin]
        if self.stage not in stages:
            self.refuse(
                f"parameter '{parameter.name}' ({builtin}): a {self.stage} entry point has no {builtin}"
            )
            return
        if _type_name(self.generator, parameter) != type_name:
            self.refuse(
                f"parameter '{parameter.name}' ({builtin}) is not a {type_name}"
            )
            return
        # The parameter reads the built-in variable, which the entry point binds by its name.
        self.renames[parameter.name] = builtin

    def plan_builtins(self):
        """Bind each ray tracing built-in the entry reads, by name or through a DXR intrinsic."""

        def rewrite(node):
            name = _call_name(node)
            if (
                isinstance(node, FunctionCallNode)
                and (name in _INTRINSIC_BUILTINS or name in _INDEX_INTRINSIC_BUILTINS)
                and not getattr(node, "arguments", None)
                and not self.generator.is_user_defined_function(name)
            ):
                if name in _INDEX_INTRINSIC_BUILTINS:
                    variable = IdentifierNode(_INDEX_INTRINSIC_BUILTINS[name])
                    return FunctionCallNode(IdentifierNode("uint"), [variable])
                return IdentifierNode(_INTRINSIC_BUILTINS[name])
            if isinstance(node, IdentifierNode) and node.name in self.renames:
                return IdentifierNode(self.renames[node.name])
            return None

        _rewrite_tree(self.func, rewrite)
        for node in _walk(self.func):
            if not isinstance(node, IdentifierNode) or node.name not in _NAMED_BUILTINS:
                continue
            stages = _NAMED_BUILTINS[node.name][2]
            if self.stage not in stages:
                self.refuse(
                    f"'{node.name}' is not available in a {self.stage} entry point"
                )
            else:
                name = node.name
                if name in _BUILTIN_ALIASES:
                    name = _BUILTIN_ALIASES[name]
                self.builtins[name] = _builtin_record(name)
        # One variable per built-in: an entry point may not declare RayTmaxKHR twice.
        _rewrite_tree(
            self.func,
            lambda node: (
                IdentifierNode(_BUILTIN_ALIASES[node.name])
                if isinstance(node, IdentifierNode) and node.name in _BUILTIN_ALIASES
                else None
            ),
        )

    def local_declarations(self, name):
        found = []
        for node in _walk(self.func):
            if isinstance(node, VariableNode) and node.name == name:
                found.append(node)
        return found

    def variable_at(self, call, accepted, location):
        """The module-scope variable that ``call`` names by ``location``, or ``None`` after a refusal."""
        found = [
            name
            for name, record in self.variables.items()
            if record["attribute"] in accepted
            and (explicit_location(record["node"]) or 0) == location
        ]
        if len(found) != 1:
            self.refuse(
                f"'{call}' names location {location}, which {len(found)} variables of its kind have"
            )
            return None
        return IdentifierNode(found[0])

    def plan_payload_copy(self, name, record, index):
        if not is_pure(index):
            self.refuse(
                "a callable index with side effects could modify its incoming payload"
            )
            return
        if name in self.callable_copies:
            return
        if self.local_declarations(name):
            self.refuse(f"a local shadows the incoming payload '{name}'")
            return
        names = FreshNames(self.generator.rust_current_program)
        names.taken.update(self.records)
        temporary = names.fresh(f"{name}_callable")
        self.callable_copies[name] = temporary
        self.records[temporary] = dict(
            record,
            node=VariableNode(temporary, record["node"].var_type),
            attribute="callable_data",
        )

    def plan_handed_values(self):
        promoted = {}
        for node in _walk(self.func):
            name = _call_name(node)
            if name not in _HANDED_VALUES:
                continue
            index, accepted, local_class, stages = _HANDED_VALUES[name]
            arguments = list(getattr(node, "arguments", None) or [])
            if self.stage not in stages:
                self.refuse(f"'{name}' is not available in a {self.stage} entry point")
                continue
            if len(arguments) <= index:
                if name == "ReportHit" and len(arguments) == 2:
                    continue
                self.refuse(
                    f"'{name}' takes {index + 1} arguments, got {len(arguments)}"
                )
                continue
            if name == "TraceRay" and len(arguments) == _GLSL_TRACE_ARGUMENTS:
                index = _GLSL_TRACE_ARGUMENTS - 1
            value = arguments[index]
            location = literal_int(value)
            if location is not None:
                value = self.variable_at(name, accepted, location)
                if value is None:
                    continue
                arguments[index] = value
                node.arguments = arguments
                if hasattr(node, "args"):
                    node.args = arguments
            if not isinstance(value, IdentifierNode):
                self.refuse(f"'{name}' hands on a value that is not a variable")
                continue
            record = self.records.get(value.name) or self.variables.get(value.name)
            if record is not None:
                if (
                    name == "CallShader"
                    and record["attribute"] == "incoming_ray_payload"
                ):
                    self.plan_payload_copy(value.name, record, arguments[0])
                    continue
                if record["attribute"] not in accepted:
                    self.refuse(
                        f"'{name}' hands on '{value.name}', which is the {record['attribute']} variable"
                    )
                continue
            declarations = self.local_declarations(value.name)
            if len(declarations) != 1:
                self.refuse(
                    f"'{name}' hands on '{value.name}', which is not a local declared once in the entry point"
                )
                continue
            declaration = declarations[0]
            type_name = self.generator.type_name_string(
                self.generator.convert_type_node_to_string(declaration.var_type)
            )
            self._add_record(value.name, declaration.var_type, type_name, local_class)
            promoted[value.name] = declaration
        hit_attributes = [
            name
            for name, record in self.records.items()
            if record["attribute"] == "hit_attribute"
        ]
        if len(hit_attributes) > 1:
            self.refuse(
                "an entry point has one hit attribute variable; it reports "
                + ", ".join(f"'{name}'" for name in sorted(hit_attributes))
            )
        return promoted

    def refuse_ray_state(self):
        for node in _walk(self.func):
            name = _call_name(node)
            if isinstance(
                node, FunctionCallNode
            ) and name in _RAY_STATE_INTRINSICS - set(_INTRINSIC_BUILTINS) - set(
                _INDEX_INTRINSIC_BUILTINS
            ):
                if not self.generator.is_user_defined_function(name):
                    self.refuse(
                        f"'{name}()' reads ray state, which the rust-gpu ray tracing entry points do not bind"
                    )

    def rewrite(self, promoted):
        _replace_declarations(self.func, promoted)
        if self.callable_copies:
            _rewrite_tree(self.func, self.copy_callable_data)
        if self.triangle_attributes is not None:
            self._rewrite_barycentrics()

    def copy_callable_data(self, node):
        # DXR permits the incoming ray payload as inout callable data. SPIR-V
        # requires its own CallableDataKHR variable, including for a guarded call.
        if _call_name(node) != "CallShader" or len(node.arguments) != 2:
            return None
        index, payload = node.arguments
        name = self.callable_copies.get(getattr(payload, "name", None))
        if name is None:
            return None
        return CommaExpressionNode(
            [
                AssignmentNode(IdentifierNode(name), payload),
                RayTracingOpNode("CallShader", [index, IdentifierNode(name)]),
                AssignmentNode(IdentifierNode(payload.name), IdentifierNode(name)),
            ]
        )

    def _rewrite_barycentrics(self):
        name = self.triangle_attributes
        allowed = 0
        for node in _walk(self.func):
            if _call_name(node) == "ReportHit":
                # ReportHit reads the bound hit attribute implicitly. Only its third
                # argument may name the record without selecting the barycentrics.
                args = node.arguments or []
                if (
                    len(args) == 3
                    and isinstance(args[2], IdentifierNode)
                    and args[2].name == name
                    and not (
                        isinstance(node, FunctionCallNode)
                        and self.generator.is_user_defined_function("ReportHit")
                    )
                ):
                    allowed += 1
            if (
                isinstance(node, MemberAccessNode)
                and isinstance(node.object, IdentifierNode)
                and node.object.name == name
            ):
                allowed += 1
                if node.member != "barycentrics":
                    self.refuse(
                        f"'{name}.{node.member}': BuiltInTriangleIntersectionAttributes has only 'barycentrics'"
                    )
        uses = sum(
            1
            for node in _walk(self.func)
            if isinstance(node, IdentifierNode) and node.name == name
        )
        if uses != allowed:
            # rust-gpu holds the barycentrics themselves, a Vec2, not the structure.
            self.refuse(
                f"'{name}' is used as a whole BuiltInTriangleIntersectionAttributes value"
            )
            return

        def rewrite(node):
            if (
                isinstance(node, MemberAccessNode)
                and isinstance(node.object, IdentifierNode)
                and node.object.name == name
                and node.member == "barycentrics"
            ):
                return IdentifierNode(name)
            return None

        _rewrite_tree(self.func, rewrite)


def _unique(name, used):
    candidate, suffix = name, 1
    while candidate in used:
        suffix += 1
        candidate = f"{name}_{suffix}"
    return candidate


def _rewrite_tree(node, rewrite):
    for field, key in list(child_slots(node)):
        child = get_child(node, field, key)
        _rewrite_tree(child, rewrite)
        replacement = rewrite(child)
        if replacement is not None:
            set_child(node, field, key, replacement)


def _replace_declarations(root, declarations):
    """Replace each declaration in ``declarations`` (name -> node) by an assignment of its initializer, or drop it."""
    targets = {id(node): node for node in declarations.values()}
    if not targets:
        return
    for node in list(_walk(root)):
        for field, value in list(vars(node).items()):
            if not isinstance(value, list) or not any(
                id(item) in targets for item in value
            ):
                continue
            replaced = []
            for item in value:
                declaration = targets.get(id(item))
                if declaration is None:
                    replaced.append(item)
                elif getattr(declaration, "initial_value", None) is not None:
                    replaced.append(
                        AssignmentNode(
                            IdentifierNode(declaration.name), declaration.initial_value
                        )
                    )
            setattr(node, field, replaced)


def lower_rust_ray_stages(generator, ast) -> None:
    """Rewrite the ray tracing entry points of ``ast`` for rust-gpu and record their interface on ``generator``.

    Adds the records to ``generator.rust_stage_values`` and the execution model of each entry point, keyed by the
    entry's ``id``, to ``generator.rust_ray_modes``.
    """
    generator.rust_ray_modes = {}
    for func in getattr(ast, "functions", None) or []:
        stage = generator_stage_name(func)
        if stage in _FUNCTION_STAGE_NAMES:
            generator.refuse_lowering(
                f"stage: {stage} entry point '{func.name}' is a stage-qualified function; rust-gpu output writes "
                "ray tracing entry points from stage blocks"
            )
    variables = _module_variables(generator, ast)
    records = {}
    builtins = {}
    used = set(getattr(generator, "rust_referenced_names", ()) or ())
    for stage_type, stage in (getattr(ast, "stages", None) or {}).items():
        name = _stage_name(stage_type)
        func = getattr(stage, "entry_point", None)
        if name not in RAY_STAGES or func is None:
            continue
        plan = _StagePlan(generator, func, name, variables)
        plan.plan_parameters()
        promoted = plan.plan_handed_values()
        plan.refuse_ray_state()
        plan.rewrite(promoted)
        plan.plan_builtins()
        builtins.update(plan.builtins)
        func.parameters = []
        if hasattr(func, "params"):
            func.params = []
        renames = {}
        for record_name, record in list(plan.records.items()):
            other = records.get(record_name)
            if other is not None and (
                other["attribute"] != record["attribute"]
                or other["type_name"] != record["type_name"]
            ):
                # Another ray stage of the crate holds another variable under this name; this entry's is renamed.
                renamed = _unique(
                    f"{name}_{record_name}", used | set(records) | set(plan.records)
                )
                used.add(renamed)
                renames[record_name] = renamed
                record = dict(
                    record, node=VariableNode(renamed, record["node"].var_type)
                )
                record_name = renamed
            records[record_name] = record
        if renames:
            _rewrite_tree(
                func,
                lambda node: (
                    IdentifierNode(renames[node.name])
                    if isinstance(node, IdentifierNode) and node.name in renames
                    else None
                ),
            )
        generator.rust_ray_modes[id(func)] = RAY_STAGES[name]
    generator.rust_stage_values.update(builtins)
    generator.rust_stage_values.update(variables)
    generator.rust_stage_values.update(records)
    generator.rust_stage_values.update(_shader_record_records(generator, ast))


def _module_variables(generator, ast):
    """The entry-parameter records of the module-scope payloads, hit attributes and callable data of ``ast``."""
    declarations = list(getattr(ast, "global_variables", None) or [])
    for stage in (getattr(ast, "stages", None) or {}).values():
        declarations += list(getattr(stage, "local_variables", None) or [])
    records = {}
    for node in declarations:
        if not isinstance(node, VariableNode):
            continue
        classes = [
            _VARIABLE_CLASSES[name]
            for attribute in getattr(node, "attributes", None) or []
            if (name := str(getattr(attribute, "name", attribute)).lower())
            in _VARIABLE_CLASSES
        ]
        if classes:
            type_name = generator.type_name_string(
                generator.rust_variable_source_type(node)
            )
            records[node.name] = _record(node, type_name, classes[0])
    return records


def _shader_record_records(generator, ast):
    """The ``#[spirv(shader_record_buffer)]`` entry-parameter record of the ``shaderRecordEXT`` block, by name.

    rust-gpu binds the ShaderRecordBufferKHR storage class (rustc_codegen_spirv/src/symbols.rs) to an entry parameter
    ``&mut T`` of the record's structure, laid out by its ``#[repr(C)]`` Rust rules: a record whose std430 or std140
    layout those rules do not reproduce (:mod:`.rust_gpu_layouts`), a ``scalar`` record, which they are not checked
    against, an array of records and a second record (GL_EXT_ray_tracing: one shaderRecordEXT block per stage) are
    refused. :mod:`..semantics.shader_records` has already refused a record that a stage without one reads.
    """
    declarations = list(getattr(ast, "global_variables", None) or [])
    for stage in (getattr(ast, "stages", None) or {}).values():
        declarations += list(getattr(stage, "local_variables", None) or [])
    referenced = getattr(generator, "rust_referenced_names", ()) or ()
    records = {}
    for node in declarations:
        name = getattr(node, "name", None)
        if not is_shader_record_buffer(node) or name in records:
            continue
        records[name] = node
    if len(records) > 1:
        generator.refuse_lowering(
            f"ray tracing: shader records {', '.join(sorted(records))}: a stage reads one shaderRecordEXT block"
        )
    result = {}
    for name, node in records.items():
        type_name = generator.type_name_string(
            generator.rust_variable_source_type(node)
        )
        layout = shader_record_memory_layout(node)
        reason = None
        if generator.is_array_type_name(type_name):
            reason = "an array of shader records has no rust-gpu entry parameter"
        elif layout not in (STD430, STD140):
            reason = f"rust-gpu output checks a record's {layout} layout against no Rust layout"
        else:
            reason = layout_mismatch(generator, type_name, layout, False)
        if reason is not None and name in referenced:
            generator.refuse_lowering(f"ray tracing: shader record '{name}': {reason}")
        result[name] = _record(node, type_name, "shader_record_buffer")
    return result


def rust_ray_stage_attribute(generator, func) -> str:
    return f"#[spirv({generator.rust_ray_modes[id(func)]})]\n"


def _reference(generator, call, argument):
    """The entry-parameter reference ``argument`` names, or a refusal."""
    name = getattr(argument, "name", None)
    record = (getattr(generator, "rust_stage_values", None) or {}).get(name)
    if record is None or not generator.is_rust_workgroup_reference(name):
        return generator.refuse_lowering(
            f"ray tracing: '{call}' hands on '{name or '?'}', which is not a ray tracing entry parameter "
            "of the function",
            "()",
        )
    return generator.rust_identifier(name)


def _expect_stage(generator, call, stages):
    stage = generator.current_shader_type
    if stage in stages:
        return True
    generator.refuse_lowering(
        f"ray tracing: '{call}' is called outside a {' or '.join(sorted(stages))} entry point",
        "()",
    )
    return False


def _acceleration_from_address(generator, arguments):
    """TraceRay and TraceRayInline borrow the handle, just as they borrow a bound resource."""
    if len(arguments) == 1:
        address = arguments[0]
        operand = generator.expression_result_type(address)
        method = {"u64": "from_u64", "Vec2<u32>": "from_vec"}.get(
            generator.map_type(operand)
        )
        if method is not None:
            value = generator.generate_expression_with_type(address, operand)
            return f"(&unsafe {{ AccelerationStructure::{method}({value}) }})"
    return generator.refuse_lowering(
        "accelerationStructureEXT requires one uint64_t or uvec2 address", "()"
    )


def _trace_ray(generator, arguments):
    if len(arguments) not in (8, _GLSL_TRACE_ARGUMENTS) or not _expect_stage(
        generator, "TraceRay", _TRACING_STAGES
    ):
        return generator.refuse_lowering(
            f"ray tracing: 'TraceRay' with {len(arguments)} arguments has no rust-gpu lowering",
            "()",
        )
    acceleration, flags, mask, offset, stride, miss, *rays, payload = arguments
    if len(rays) == 1:
        ray_type = generator.type_name_string(generator.expression_result_type(rays[0]))
        if ray_type != "RayDesc" or not isinstance(rays[0], IdentifierNode):
            return generator.refuse_lowering(
                "ray tracing: 'TraceRay' takes a RayDesc variable", "()"
            )
        rays = [MemberAccessNode(rays[0], field) for field in _RAY_DESC_FIELDS]
    flags_text = generator.generate_expression_with_type(flags, "uint")
    integers = [
        f"({generator.generate_expression_with_type(value, 'uint')}) as i32"
        for value in (mask, offset, stride, miss)
    ]
    ray_values = [
        generator.generate_expression_with_type(value, type_name)
        for value, type_name in zip(rays, ("vec3", "float", "vec3", "float"))
    ]
    operands = [
        f"spirv_std::ray_tracing::RayFlags::from_bits_retain({flags_text})",
        *integers,
        *ray_values,
        _reference(generator, "TraceRay", payload),
    ]
    return f"unsafe {{ {generator.generate_expression(acceleration)}.trace_ray({', '.join(operands)}) }}"


def _call_shader(generator, arguments):
    if len(arguments) != 2 or not _expect_stage(
        generator, "CallShader", _CALLING_STAGES
    ):
        return generator.refuse_lowering(
            "ray tracing: 'CallShader' takes a shader index and the callable data", "()"
        )
    index, data = arguments
    value = getattr(index, "value", None)
    text = str(value).rstrip("uU") if value is not None else ""
    reference = _reference(generator, "CallShader", data)
    if isinstance(index, LiteralNode) and text.isdigit() and int(text) < 2**32:
        return f"unsafe {{ spirv_std::arch::execute_callable::<_, {int(text)}>({reference}) }}"
    scalar = generator.normalize_scalar_type(generator.expression_result_type(index))
    if scalar not in ("u32", "i32") or isinstance(index, LiteralNode):
        return generator.refuse_lowering(
            "ray tracing: 'CallShader' needs an integer literal or a 32-bit shader index",
            "()",
        )
    # spirv-std's execute_callable only accepts a const ID. The instruction
    # itself accepts any 32-bit unsigned scalar, including a buffer load.
    value = generator.generate_expression(index)
    if scalar == "i32":
        value = f"({value} as u32)"
    return (
        'unsafe { asm!("OpExecuteCallableKHR {index} {data}", '
        f"index = in(reg) {value}, data = in(reg) {reference}); }}"
    )


def _report_hit(generator, call, arguments):
    if len(arguments) not in (2, 3) or not _expect_stage(
        generator, call, frozenset({"ray_intersection"})
    ):
        return generator.refuse_lowering(
            f"ray tracing: '{call}' takes a hit distance, a hit kind and the hit attributes",
            "()",
        )
    if len(arguments) == 3:
        # The attributes are the stage's hit attribute variable (lower_rust_ray_stages), which the report reads.
        _reference(generator, call, arguments[2])
    t = generator.generate_expression_with_type(arguments[0], "float")
    kind = generator.generate_expression_with_type(arguments[1], "uint")
    return f"unsafe {{ spirv_std::arch::report_intersection({t}, {kind}) }}"


def generate_rust_ray_call(generator, expr):
    """The spirv-std call of a ray tracing built-in, or ``None`` when ``expr`` is not one."""
    call = _call_name(expr)
    if call not in RAY_CALLS:
        return None
    if isinstance(expr, FunctionCallNode) and generator.is_user_defined_function(call):
        return None
    arguments = list(getattr(expr, "arguments", None) or [])
    if call == "accelerationStructureEXT":
        return _acceleration_from_address(generator, arguments)
    if call == "TraceRay":
        return _trace_ray(generator, arguments)
    if call in _CALL_SHADER_CALLS:
        return _call_shader(generator, arguments)
    if call in _REPORT_CALLS:
        return _report_hit(generator, call, arguments)
    any_hit = frozenset({"ray_any_hit"})
    if arguments or not _expect_stage(generator, call, any_hit):
        return generator.refuse_lowering(
            f"ray tracing: '{call}' takes no arguments and ends an any-hit invocation",
            "()",
        )
    instruction = "ignore_intersection" if call in _IGNORE_CALLS else "terminate_ray"
    return f"unsafe {{ spirv_std::arch::{instruction}() }}"
