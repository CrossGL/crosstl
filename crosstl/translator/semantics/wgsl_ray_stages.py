"""Ray tracing pipeline stages for WGSL, which has them in naga's extension ``wgpu_ray_tracing_pipeline``.

A ray generation, closest-hit, any-hit or miss shader arrives in the form GL_EXT_ray_tracing gives it
(:mod:`.dxr_ray_interfaces` brings DXR's into that one): payloads are variables of the module, ``traceRayEXT`` names
one by its location, and ray state is read from built-in variables. naga's form is close to that::

    var<incoming_ray_payload> payload: Payload;
    var<ray_payload> shadow: Payload;
    @closest_hit
    @incoming_payload(payload)
    fn ray_closest_hit_main(@builtin(world_ray_direction) direction: vec3<f32>) {
        traceRay(scene, RayDesc(flags, mask, t_min, t_max, origin, direction), &shadow);
    }

:func:`lower_wgsl_ray_stages` moves the payloads into those address spaces, hands ``traceRay`` the variable itself
and gives a DXR program's own ``RayDesc`` another name, since the extension declares a structure by that name.

naga 30 always traces with hit group offset, stride and miss shader 0. It gives a hit shader no barycentrics, ray
flags, corners or cluster number, lets no any-hit shader ignore a hit or end the search, and has no intersection or
callable shaders and no hit objects. All of these are refused.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.spirv_ray_builtins import ray_constant_value
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .hub_types import iter_functions
from .rewrite import set_child
from .stage_varyings import FreshNames, literal_int, slots
from .stage_varyings import stages as _stages

__all__ = ["RAY_PAYLOAD", "WgslRayStageUnsupportedError", "lower_wgsl_ray_stages"]

# The annotation of a stage node that names its incoming payload.
RAY_PAYLOAD = "wgsl_ray_payload"
_OUTGOING = frozenset({"raypayloadext", "raypayloadnv"})
_INCOMING = frozenset({"raypayloadinext", "raypayloadinnv"})
_ATTRIBUTES = frozenset({"hitattributeext", "hitattributenv"})
_HIT_STAGES = frozenset({"ray_closest_hit", "ray_any_hit", "ray_miss"})
_RAY_STAGES = _HIT_STAGES | {"ray_generation", "ray_intersection", "ray_callable"}
_MISSING_VALUES = {
    "gl_IncomingRayFlagsEXT": "the flags of the ray",
    "gl_IncomingRayFlagsNV": "the flags of the ray",
}
# The operands of ``traceRayEXT`` that naga fixes at 0.
_FIXED = {3: "hit group offset", 4: "hit group stride", 5: "miss shader index"}


class WgslRayStageUnsupportedError(TranslationDiagnostic):
    """A ray tracing construct that naga's ``wgpu_ray_tracing_pipeline`` extension does not have."""

    def __init__(self, detail, *, reason):
        self.reason_code = reason
        self.missing_capabilities = (f"wgsl.ray-stage.{reason}",)
        super().__init__(
            f"WGSL target cannot write {detail}",
            target="wgsl",
            code=f"{CODE_PREFIX}wgsl-ray-stage-unsupported",
        )


def lower_wgsl_ray_stages(program, target) -> int:
    """Rewrite the ray tracing stage of ``program`` for the WGSL generator; returns how many stages it has."""
    if str(target or "").lower() not in ("wgsl", "webgpu") or not isinstance(
        program, A.ShaderNode
    ):
        return 0
    ray_stages = [stage for stage in _stages(program) if _name(stage) in _RAY_STAGES]
    if not ray_stages:
        return 0
    for stage in ray_stages:
        if _name(stage) in ("ray_intersection", "ray_callable"):
            kind = _name(stage).split("_")[1]
            raise WgslRayStageUnsupportedError(
                f"the {kind} shader '{stage.entry_point.name}': naga's ray tracing pipelines have none",
                reason=kind,
            )
    _drop_unread_attributes(program, ray_stages)
    outgoing, incoming = _declare_payloads(program, ray_stages)
    for function in iter_functions(program):
        if function.body is not None:
            _lower_function(function, outgoing | incoming)
    _rename_ray_structure(program)
    for stage in ray_stages:
        if _name(stage) in _HIT_STAGES:
            stage.annotations[RAY_PAYLOAD] = _incoming_name(program, stage, incoming)
    return len(ray_stages)


def _name(stage):
    return str(getattr(stage.stage, "value", stage.stage)).lower()


def _names(node):
    return {
        str(getattr(item, "name", item)).lower()
        for field in ("attributes", "qualifiers")
        for item in getattr(node, field, None) or []
    }


def _owners(program, ray_stages):
    """The lists that hold module variables."""
    return [program.global_variables] + [
        stage.local_variables for stage in ray_stages if stage.local_variables
    ]


def _location(variable):
    for attribute in variable.attributes or []:
        if str(attribute.name).lower() == "location":
            return literal_int((attribute.arguments or [None])[0])
    return None


def _reads(program, name):
    return [
        node
        for function in iter_functions(program)
        for _parent, _field, _key, node in slots(function.body)
        if isinstance(node, A.IdentifierNode) and node.name == name
    ]


def _drop_unread_attributes(program, ray_stages):
    """Remove the hit attributes that nothing reads, with the copy DXR's parameter became, and refuse the others."""
    for variables in _owners(program, ray_stages):
        for variable in list(variables):
            if not _names(variable) & _ATTRIBUTES:
                continue
            for stage in ray_stages:
                statements = stage.entry_point.body.statements
                statements[:] = [
                    statement
                    for statement in statements
                    if not (
                        isinstance(statement, A.VariableNode)
                        and isinstance(statement.initial_value, A.IdentifierNode)
                        and statement.initial_value.name == variable.name
                        and not _reads(program, statement.name)
                    )
                ]
            if _reads(program, variable.name):
                raise WgslRayStageUnsupportedError(
                    "the hit attributes (barycentrics) of a hit shader: naga's ray tracing pipelines do not give them",
                    reason="hit-attributes",
                )
            variables.remove(variable)


def _declare_payloads(program, ray_stages):
    """Put the payloads in their address spaces; returns the outgoing and the incoming ones by location and name."""
    outgoing, incoming = {}, {}
    for variables in _owners(program, ray_stages):
        for variable in variables:
            names = _names(variable)
            if names & _OUTGOING:
                found, space = outgoing, "ray_payload"
            elif names & _INCOMING:
                found, space = incoming, "incoming_ray_payload"
            else:
                continue
            location = _location(variable)
            found[variable.name] = found[0 if location is None else location] = (
                variable.name
            )
            variable.qualifiers, variable.attributes = [space], []
    return outgoing, incoming


def _incoming_name(program, stage, incoming):
    """The payload a hit or miss shader names, which it must even when it uses none."""
    if incoming:
        used = {
            node.name
            for function in [stage.entry_point, *(stage.local_functions or [])]
            for _parent, _field, _key, node in slots(function.body)
            if isinstance(node, A.IdentifierNode)
        }
        names = list(incoming.values())
        return next((name for name in names if name in used), names[0])
    name = FreshNames(program)("ray_payload_in")
    program.global_variables.append(
        A.VariableNode(
            name, A.PrimitiveType("uint"), qualifiers=["incoming_ray_payload"]
        )
    )
    incoming[name] = name
    return name


def _lower_function(function, payloads):
    declared = {parameter.name for parameter in function.parameters or []}
    for parent, field, key, node in list(slots(function.body)):
        if isinstance(node, A.RayTracingOpNode):
            _lower_operation(node, payloads)
        elif isinstance(node, A.IdentifierNode) and node.name not in declared:
            if node.name in _MISSING_VALUES:
                raise WgslRayStageUnsupportedError(
                    f"{_MISSING_VALUES[node.name]}: naga's ray tracing pipelines do not give them",
                    reason="ray-flags",
                )
            value = ray_constant_value(node.name)
            if value is not None:
                set_child(
                    parent, field, key, A.LiteralNode(value, A.PrimitiveType("uint"))
                )


def _lower_operation(node, payloads):
    arguments = node.arguments
    if node.operation != "TraceRay" or len(arguments) != 11:
        raise WgslRayStageUnsupportedError(
            f"{node.operation}: naga's ray tracing pipelines have only traceRay",
            reason="ray-call",
        )
    for index, label in _FIXED.items():
        if literal_int(arguments[index]) != 0:
            raise WgslRayStageUnsupportedError(
                f"a trace whose {label} is not the literal 0: naga traces with 0",
                reason="trace-operand",
            )
    payload = arguments[10]
    name = payloads.get(
        payload.name if isinstance(payload, A.IdentifierNode) else literal_int(payload)
    )
    if name is None:
        raise WgslRayStageUnsupportedError(
            "a trace whose payload is not the location of a payload variable",
            reason="trace-payload",
        )
    scene, flags, mask = arguments[:3]
    origin, t_min, direction, t_max = arguments[6:10]

    def convert(kind, value):
        return A.FunctionCallNode(A.IdentifierNode(kind), [value])

    node.arguments = [
        scene,
        convert("uint", flags),
        convert("uint", mask),
        convert("float", t_min),
        convert("float", t_max),
        origin,
        direction,
        A.IdentifierNode(name),
    ]


def _rename_ray_structure(program):
    structs = [struct for struct in program.structs or [] if struct.name == "RayDesc"]
    if not structs:
        return
    name = FreshNames(program)("ray_description")
    structs[0].name = name
    for node in [program, *program.walk()]:
        if isinstance(node, A.IdentifierNode) and node.name == "RayDesc":
            node.name = name
        for value in vars(node).values():
            while isinstance(value, A.ArrayType):
                value = value.element_type
            if isinstance(value, A.NamedType) and value.name == "RayDesc":
                value.name = name
