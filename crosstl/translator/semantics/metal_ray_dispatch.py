"""Ray tracing stages spelled the way the Metal generator reads them.

A Metal ray tracing pipeline has no ray generation stage of its own: the host dispatches a compute kernel over the
launch grid, and the kernel traces rays with ``intersector<>::intersect`` (Metal Shading Language Specification,
section 6.18 "Ray-Tracing Functions"). CrossGL's ``ray_generation`` stage therefore becomes a ``kernel``.

A program that traces rays through hit and miss shaders, or that is one of those shaders
(:func:`uses_metal_ray_pipeline`), becomes the functions of a pipeline, which :mod:`..codegen.metal_ray_pipeline`
writes. For it, :func:`lower_metal_ray_dispatch` gives GLSL's ray interfaces their DXR form, so that the generator
reads one spelling.

Every other program calls its functions itself: a kernel that only intersects, an intersection stage that returns
Metal's result, or a program that declares Metal function tables. The generator printed the GLSL launch built-ins
(``gl_LaunchIDEXT``, ``gl_LaunchSizeEXT``) and the DXR intrinsics (``DispatchRaysIndex()``,
``DispatchRaysDimensions()``) of such a program verbatim, which MSL does not declare, and the GLSL ray flag constants
(``gl_RayFlagsOpaqueEXT``) likewise. :func:`lower_metal_ray_dispatch` rewrites them:

* in a ray generation stage, the launch index becomes ``gl_GlobalInvocationID``, which the generator receives as
  the kernel's ``[[thread_position_in_grid]]``, and the launch size becomes ``gl_LaunchSizeEXT``, which it receives
  as ``[[threads_per_grid]]``: both ``uint3``, the type of the GLSL built-ins and the DXR intrinsics;
* a GLSL ray flag constant becomes the DXR constant of the same value (``GL_EXT_ray_tracing`` section 8.19 and the
  DXR ``RAY_FLAG`` enumeration agree bit for bit), which the generator prints as its value;
* DXR's ``BuiltInTriangleIntersectionAttributes``, the hit attributes of a closest-hit or any-hit stage on a
  triangle, is declared as the struct of its one ``float2 barycentrics`` member, which MSL does not predeclare. The
  stage's ``[[visible]]`` function takes it as an ordinary argument, which a caller fills from the
  ``triangle_barycentric_coord`` of its ``intersection_result`` (MSL section 6.18); the generator printed the
  HLSL type name, which the Metal compiler rejects.

Refused with :class:`MetalRayDispatchUnsupportedError`:

* the launch index or size in any other ray stage: those stages become ``[[visible]]`` functions, which receive no
  grid position (MSL section 5.1.4 lists the attributes a kernel's parameters may take);
* in those stages, the state of the ray the stage runs for (``gl_WorldRayDirectionEXT``, ``gl_HitTEXT``,
  ``WorldRayDirection()``, ``RayTCurrent()``, ``ObjectToWorld3x4()``, ...): a ``[[visible]]`` function receives only
  its caller's arguments, and ``intersector<>::intersect`` calls no hit or miss function with the ray. The
  generator emitted those names verbatim;
* a GLSL ``traceRayEXT`` whose payload location names a ``rayPayloadEXT`` variable. Only the closest-hit and miss
  shaders a trace invokes write that payload, and ``intersector<>::intersect`` invokes neither: Metal has no shader
  binding table and returns the ``intersection_result`` to the kernel instead. The generator declared the payload as
  a zero constant, so the kernel read zero where the traced value belonged.
"""

from __future__ import annotations

import re

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .dxr_ray_interfaces import declare_dxr_builtin_structs, defined_function_names
from .hlsl_ray_interfaces import (
    _CONSTANTS,
    RayInterfaceUnsupportedError,
    _attribute_names,
    _functions,
    _literal_int,
    _location,
    _stage_label,
    _stages,
    _transform,
    _walk,
    lower_glsl_ray_interfaces,
)
from .shader_records import is_shader_record_buffer

__all__ = [
    "MetalRayDispatchUnsupportedError",
    "lower_metal_ray_dispatch",
    "returns_nothing",
    "uses_metal_ray_pipeline",
]

TARGETS = frozenset({"metal"})
S = A.ShaderStage
_RAY_STAGES = frozenset(
    {
        S.RAY_GENERATION,
        S.RAY_INTERSECTION,
        S.RAY_CLOSEST_HIT,
        S.RAY_MISS,
        S.RAY_ANY_HIT,
        S.RAY_CALLABLE,
    }
)
# Stages that a trace or a call runs. Metal output writes them as functions of a ray tracing pipeline.
_PIPELINE_STAGES = frozenset(
    {"ray_closest_hit", "ray_any_hit", "ray_miss", "ray_callable"}
)
_METAL_RAY_TYPES = re.compile(
    r"\b(?:\w+_function_table|primitive_acceleration_structure)\b"
)
_TRIANGLE_VERTICES = frozenset(
    {"gl_HitTriangleVertexPositionsEXT", "gl_HitTriangleVertexPositionsNV"}
)
# Launch value spellings -> the name the Metal generator binds to a kernel attribute.
_LAUNCH_INDEX = "gl_GlobalInvocationID"
_LAUNCH_SIZE = "gl_LaunchSizeEXT"
_LAUNCH_VARIABLES = {
    "gl_LaunchIDEXT": _LAUNCH_INDEX,
    "gl_LaunchIDNV": _LAUNCH_INDEX,
    "gl_LaunchSizeEXT": _LAUNCH_SIZE,
    "gl_LaunchSizeNV": _LAUNCH_SIZE,
}
_LAUNCH_CALLS = {
    "DispatchRaysIndex": _LAUNCH_INDEX,
    "DispatchRaysDimensions": _LAUNCH_SIZE,
}
_LAUNCH_NAMES = {**_LAUNCH_VARIABLES, **_LAUNCH_CALLS}
_RAY_FLAGS = {
    name: value for name, value in _CONSTANTS.items() if name.startswith("gl_RayFlags")
}
_PAYLOAD_ATTRIBUTES = frozenset({"raypayloadext", "raypayloadnv"})
_TRIANGLE_ATTRIBUTES = "BuiltInTriangleIntersectionAttributes"
# The state of the ray a hit, miss or intersection shader runs for: GLSL_EXT_ray_tracing section 8.19 and
# GL_NV_ray_tracing built-ins, and the DXR intrinsics that read the same values.
_RAY_STATE_VARIABLES = frozenset(
    (
        "gl_WorldRayOriginEXT gl_WorldRayDirectionEXT gl_ObjectRayOriginEXT gl_ObjectRayDirectionEXT "
        "gl_RayTminEXT gl_RayTmaxEXT gl_HitTEXT gl_HitKindEXT gl_IncomingRayFlagsEXT gl_InstanceCustomIndexEXT "
        "gl_GeometryIndexEXT gl_ObjectToWorldEXT gl_WorldToObjectEXT gl_ObjectToWorld3x4EXT gl_WorldToObject3x4EXT "
        "gl_WorldRayOriginNV gl_WorldRayDirectionNV gl_ObjectRayOriginNV gl_ObjectRayDirectionNV gl_RayTminNV "
        "gl_RayTmaxNV gl_HitTNV gl_HitKindNV gl_IncomingRayFlagsNV gl_InstanceCustomIndexNV gl_ObjectToWorldNV "
        "gl_WorldToObjectNV gl_PrimitiveID gl_InstanceID"
    ).split()
)
_RAY_STATE_CALLS = frozenset(
    (
        "WorldRayOrigin WorldRayDirection ObjectRayOrigin ObjectRayDirection RayTMin RayTCurrent HitKind "
        "RayFlags PrimitiveIndex InstanceIndex InstanceID GeometryIndex ObjectToWorld ObjectToWorld3x4 "
        "ObjectToWorld4x3 WorldToObject WorldToObject3x4 WorldToObject4x3"
    ).split()
)


class MetalRayDispatchUnsupportedError(TranslationDiagnostic):
    """A ray tracing launch value or trace that a Metal kernel or visible function cannot express."""

    def __init__(self, stage, capability, detail):
        self.stage = stage
        self.missing_capabilities = (f"metal.{capability}",)
        super().__init__(
            f"Metal {stage} stage: {detail}",
            target="metal",
            code=f"{CODE_PREFIX}metal-ray-dispatch-unsupported",
        )


def _call_name(node, defined):
    if not isinstance(node, A.FunctionCallNode) or node.arguments:
        return None
    function = node.function
    name = function.name if isinstance(function, A.IdentifierNode) else function
    if not isinstance(name, str) or name not in _LAUNCH_CALLS or name in defined:
        return None
    return name


def _launch_name(node, defined):
    if isinstance(node, A.IdentifierNode) and node.name in _LAUNCH_VARIABLES:
        return node.name
    return _call_name(node, defined)


def _payload_variables(program, stage):
    """Module- and stage-scope ``rayPayloadEXT`` variables, as (name, location) pairs."""
    variables = [
        *(getattr(program, "global_variables", None) or []),
        *(getattr(stage, "local_variables", None) or []),
    ]
    return [
        (variable.name, _location(variable))
        for variable in variables
        if any(
            name.lower() in _PAYLOAD_ATTRIBUTES for name in _attribute_names(variable)
        )
    ]


def _traced_payload(call, payloads):
    """The ``rayPayloadEXT`` variable a GLSL-form trace names by its location, or None."""
    if call.operation != "TraceRay" or len(call.arguments) != 11:
        return None
    location = _literal_int(call.arguments[10])
    for name, declared in payloads:
        if location is None or declared is None or declared == location:
            return name
    return None


def _stage_functions(program, stage):
    functions = list(getattr(stage, "local_functions", None) or [])
    if getattr(stage, "entry_point", None) is not None:
        functions.append(stage.entry_point)
    if len(_stages(program)) == 1:
        # Module-scope helpers belong to the program's only stage.
        functions.extend(getattr(program, "functions", None) or [])
    return functions


def _rewrite(node, defined):
    if isinstance(node, A.IdentifierNode) and node.name in _RAY_FLAGS:
        return A.IdentifierNode(_RAY_FLAGS[node.name])
    name = _launch_name(node, defined)
    if name is None or name == _LAUNCH_NAMES[name]:
        return None
    return A.IdentifierNode(_LAUNCH_NAMES[name])


def _refuse_launch_values(stage, functions, where, defined):
    for function in functions:
        for node in _walk(function):
            name = _launch_name(node, defined)
            if name is not None:
                raise MetalRayDispatchUnsupportedError(
                    _stage_label(stage),
                    "ray-launch-value",
                    f"{name} reads the ray launch grid, which only the ray generation kernel's entry point "
                    f"receives ([[thread_position_in_grid]], [[threads_per_grid]]); {where}, so pass the value "
                    "to it as an argument",
                )


def _ray_state_name(node, defined):
    if isinstance(node, A.IdentifierNode) and node.name in _RAY_STATE_VARIABLES:
        return node.name
    if isinstance(node, A.FunctionCallNode) and not node.arguments:
        function = node.function
        name = function.name if isinstance(function, A.IdentifierNode) else function
        if isinstance(name, str) and name in _RAY_STATE_CALLS and name not in defined:
            return f"{name}()"
    return None


def _refuse_ray_state(stage, functions, defined):
    for function in functions:
        for node in _walk(function):
            name = _ray_state_name(node, defined)
            if name is not None:
                raise MetalRayDispatchUnsupportedError(
                    _stage_label(stage),
                    "ray-state-value",
                    f"{name} reads the state of the ray this stage runs for, but the stage becomes a [[visible]] "
                    "function, which receives only the arguments its caller passes: intersector<>::intersect "
                    "returns the hit to the kernel and invokes no hit or miss function with the ray (MSL "
                    "section 6.18), so pass the value to it as an argument",
                )


def _refuse_traced_payloads(program, stage, functions):
    payloads = _payload_variables(program, stage)
    if not payloads:
        return
    for function in functions:
        for node in _walk(function):
            if not isinstance(node, A.RayTracingOpNode):
                continue
            name = _traced_payload(node, payloads)
            if name is not None:
                raise MetalRayDispatchUnsupportedError(
                    _stage_label(stage),
                    "ray-payload-shader-binding-table",
                    f"traceRayEXT writes rayPayloadEXT '{name}' through the closest-hit and miss shaders it "
                    "invokes, but Metal has no shader binding table: intersector<>::intersect invokes no "
                    "closest-hit or miss function and returns an intersection_result to the kernel instead",
                )


def _variables(program):
    """The variables that the program and its stages declare."""
    yield from getattr(program, "global_variables", None) or []
    for stage in _stages(program):
        yield from getattr(stage, "local_variables", None) or []


def _uses_metal_ray_forms(program):
    """Whether the program itself uses what only Metal has.

    That is a function table, an acceleration structure of primitives, or a parameter in the ``ray_data`` space.
    """
    declarations = [
        *_variables(program),
        *(
            parameter
            for function in _functions(program)
            for parameter in function.parameters or []
        ),
    ]
    return any(
        _METAL_RAY_TYPES.search(str(getattr(node, "param_type", None) or node.var_type))
        or "ray_data" in _attribute_names(node)
        for node in declarations
        if isinstance(node, (A.VariableNode, A.ParameterNode))
    )


def returns_nothing(function):
    return_type = getattr(function, "return_type", None)
    return return_type is None or getattr(return_type, "name", None) == "void"


def uses_metal_ray_pipeline(program) -> bool:
    """Whether Metal output writes ``program`` as stages of a ray tracing pipeline (:mod:`.metal_ray_pipeline`).

    A program that uses what only Metal has (:func:`_uses_metal_ray_forms`) keeps its scheme, and an intersection stage that
    returns a value is a Metal intersection function already.
    """
    from ..codegen.stage_utils import collect_stage_entry_records

    if not isinstance(program, A.ShaderNode):
        return False
    entries = collect_stage_entry_records(
        program, None, _PIPELINE_STAGES | {"ray_intersection", "ray_generation"}
    )
    if not entries or _uses_metal_ray_forms(program):
        return False
    for _entry_id, stage, entry in entries:
        if stage in _PIPELINE_STAGES:
            return True
        if stage == "ray_intersection" and returns_nothing(entry):
            return True
    if all(stage != "ray_generation" for _entry_id, stage, _entry in entries):
        return False
    return any(is_shader_record_buffer(node) for node in _variables(program)) or any(
        isinstance(node, A.RayTracingOpNode)
        and node.operation in {"TraceRay", "CallShader"}
        for function in _functions(program)
        for node in _walk(function)
    )


def _give_one_ray_spelling(program):
    """Spell a ray tracing pipeline's interfaces as DXR does, which is what the Metal generator writes stages from."""
    for stage in _stages(program):
        if any(
            isinstance(node, A.IdentifierNode) and node.name in _TRIANGLE_VERTICES
            for node in _walk(stage)
        ):
            raise MetalRayDispatchUnsupportedError(
                _stage_label(stage),
                "hit-triangle-vertex-positions",
                "Metal gives a hit shader the primitive's index and barycentric coordinates, not the positions of "
                "its vertices (gl_HitTriangleVertexPositionsEXT); read them from the vertex buffer",
            )
    try:
        lower_glsl_ray_interfaces(program, {"gl_CullMaskEXT"})
    except RayInterfaceUnsupportedError as error:
        raise MetalRayDispatchUnsupportedError(
            error.stage, error.capability, error.detail
        ) from error
    declare_dxr_builtin_structs(program, (_TRIANGLE_ATTRIBUTES,))
    return sum(
        1 for stage in _stages(program) if getattr(stage, "stage", None) in _RAY_STAGES
    )


def lower_metal_ray_dispatch(program, target) -> int:
    """Rewrite ``program``'s ray launch values and ray flags for Metal; returns how many ray stages it visited."""
    if str(target or "").lower() not in TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return 0
    if uses_metal_ray_pipeline(program):
        return _give_one_ray_spelling(program)
    visited = 0
    defined = defined_function_names(program)
    for stage in _stages(program):
        if getattr(stage, "stage", None) not in _RAY_STAGES:
            continue
        visited += 1
        functions = _stage_functions(program, stage)
        if stage.stage is S.RAY_GENERATION:
            _refuse_traced_payloads(program, stage, functions)
            helpers = [f for f in functions if f is not stage.entry_point]
            for helper in helpers:
                _refuse_launch_values(
                    stage,
                    [helper],
                    f"helper '{helper.name}' is an ordinary function",
                    defined,
                )
        else:
            _refuse_launch_values(
                stage, functions, "this stage becomes a [[visible]] function", defined
            )
            _refuse_ray_state(stage, functions, defined)
        for function in functions:
            _transform(function, lambda node: _rewrite(node, defined))
    declare_dxr_builtin_structs(program, (_TRIANGLE_ATTRIBUTES,))
    return visited
