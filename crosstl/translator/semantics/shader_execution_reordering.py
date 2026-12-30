"""Shader execution reordering: HLSL's ``dx::MaybeReorderThread``, kept for Direct3D and refused for other targets.

A ray generation shader asks the scheduler to reorder the threads of a wave around a coherence hint with
``dx::MaybeReorderThread(CoherenceHint, NumCoherenceHintBitsFromLSB)``, the overload that takes no hit object (HLSL
Shader Model 6.9; DirectX Raytracing 1.2, "Shader Execution Reordering"). CrossGL spells the call the way HLSL does,
``dx::MaybeReorderThread(hint, bits)``, and the DirectX generator writes it back unchanged, which DXC compiles.

Vulkan has the operation through the ``shader_invocation_reorder`` extensions (``reorderThreadEXT`` in GLSL,
``OpReorderThreadWithHintEXT`` in SPIR-V) and Slang spells it ``ReorderThread``. The GLSL generator lowers the
two-argument overload to ``reorderThreadEXT(hint, bits)`` under ``GL_EXT_shader_invocation_reorder``
(:mod:`crosstl.translator.codegen.glsl_invocation_reorder`), the SPIR-V generator to ``OpReorderThreadWithHintEXT``
(:mod:`crosstl.translator.codegen.spirv_invocation_reorder`) and the Slang generator to ``ReorderThread(hint, bits)``,
so that overload passes this rule for those three targets, as the overloads that take a hit object do
(:mod:`.glsl_hit_objects`, :mod:`crosstl.translator.codegen.slang_hit_objects`). All of them take it in ray generation shaders only, as HLSL
does; the GLSL generator checks the stage itself and this rule checks it for the others. Metal runs ray generation
shaders as kernels that trace rays, and has no such intrinsic. The operation asks for a faster order of the threads and
changes no result, so Metal output leaves it out. GLSL ES, WGSL, CUDA C++, HIP, rust-gpu and Mojo have neither.
:func:`refuse_shader_execution_reordering` refuses every other call on every target but Direct3D with
:class:`ShaderExecutionReorderingUnsupportedError` before generation, so a program that reorders its threads never
reaches a target as a call its compiler cannot resolve.

The ``dx::HitObject`` type and its static methods are outside this rule (:mod:`.hit_objects`).
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .hlsl_ray_interfaces import _transform
from .hub_types import call_name, iter_functions
from .rewrite import is_pure, pure_user_function_names

__all__ = [
    "HINT_REORDERING_TARGETS",
    "REORDER_THREAD_CALLS",
    "REORDERING_TARGETS",
    "ShaderExecutionReorderingUnsupportedError",
    "refuse_shader_execution_reordering",
]

# The HLSL spelling of the Shader Model 6.9 reorder intrinsic.
REORDER_THREAD_CALLS = frozenset({"dx::MaybeReorderThread"})
# Targets that keep the HLSL spelling: the Direct3D generators and CrossGL itself.
REORDERING_TARGETS = frozenset(
    {"directx", "hlsl", "dx11", "dx12", "d3d11", "d3d12", "cgl", "crossgl"}
)
# Targets with the operation under another name: GLSL's reorderThreadEXT, SPIR-V's OpReorderThreadWithHintEXT and
# OpReorderThreadWithHitObjectEXT and Slang's ReorderThread.
HINT_REORDERING_TARGETS = frozenset({"opengl", "vulkan", "slang"})
# Targets that run a ray generation shader without the operation, which only asks for a faster order.
UNORDERED_TARGETS = frozenset({"metal"})
_STAGE_CHECKED_TARGETS = frozenset({"vulkan", "slang", "metal"})
_RAY_GENERATION_STAGES = frozenset({"ray_generation", "raygeneration", "raygen"})
_REASONS = {
    "vulkan": (
        "SPV_EXT_shader_invocation_reorder has the operation in ray generation shaders only"
    ),
    "metal": "HLSL has the operation in ray generation shaders only",
    "opengl": (
        "GL_EXT_shader_invocation_reorder has the operation in ray generation shaders only"
    ),
    "webgl": "GLSL ES 3.00 has no shader execution reordering intrinsic",
    "wgsl": "WGSL has no shader execution reordering intrinsic",
    "cuda": "CUDA C++ has no shader execution reordering intrinsic",
    "hip": "HIP C++ has no shader execution reordering intrinsic",
    "slang": "Slang has ReorderThread in ray generation shaders only",
    "rust": "rust-gpu has no shader execution reordering intrinsic",
    "mojo": "Mojo has no shader execution reordering intrinsic",
}


class ShaderExecutionReorderingUnsupportedError(TranslationDiagnostic):
    """A shader execution reordering call for a target whose generator does not carry it."""

    def __init__(self, target, name, *, source_location=None):
        self.source_location = source_location
        self.missing_capabilities = (f"{target}.shader-execution-reordering",)
        reason = _REASONS.get(
            target, f"{target} has no shader execution reordering operation"
        )
        super().__init__(
            f"{name} (HLSL Shader Model 6.9 shader execution reordering) cannot be carried to {target}: "
            f"{reason}",
            target=target,
            code=f"{CODE_PREFIX}{target}-shader-execution-reordering-unsupported",
        )


def _called_outside_ray_generation(program) -> bool:
    """Whether an entry point of another stage reaches a reorder call."""
    functions = {}
    for function in iter_functions(program):
        functions.setdefault(getattr(function, "name", None), []).append(function)
    stages = getattr(program, "stages", None) or {}
    for key, stage in stages.items() if isinstance(stages, dict) else enumerate(stages):
        name = getattr(
            getattr(stage, "stage", key), "value", getattr(stage, "stage", key)
        )
        if str(name).lower() in _RAY_GENERATION_STAGES:
            continue
        pending, seen = [getattr(stage, "entry_point", None)], set()
        while pending:
            function = pending.pop()
            if function is None or id(function) in seen:
                continue
            seen.add(id(function))
            for node in function.walk():
                if isinstance(node, A.FunctionCallNode):
                    if call_name(node) in REORDER_THREAD_CALLS:
                        return True
                    pending += functions.get(call_name(node), [])
    return False


def _leave_out_reorder_calls(program):
    """Remove the reorder calls of ``program``, and keep what their operands do besides having a value."""
    pure = pure_user_function_names(list(iter_functions(program)))

    def effects(call):
        if (
            isinstance(call, A.FunctionCallNode)
            and call_name(call) in REORDER_THREAD_CALLS
        ):
            return [
                argument for argument in call.arguments if not is_pure(argument, pure)
            ]
        return None

    for block in list(program.walk()):
        if not isinstance(block, A.BlockNode):
            continue
        statements = []
        for statement in block.statements:
            arguments = effects(getattr(statement, "expression", None))
            if arguments is not None:
                statements.extend(A.ExpressionStatementNode(arg) for arg in arguments)
            else:
                statements.append(statement)
        block.statements[:] = statements

    # Calls in a loop update or comma expression must stay at their evaluation site.
    def keep_effects(node):
        arguments = effects(node)
        if arguments is None:
            return None
        if not arguments:
            return A.LiteralNode(0, A.PrimitiveType("int"))
        return arguments[0] if len(arguments) == 1 else A.CommaExpressionNode(arguments)

    _transform(program, keep_effects)


def refuse_shader_execution_reordering(program, target) -> None:
    """Raise :class:`ShaderExecutionReorderingUnsupportedError` for the first reorder call ``target`` cannot carry.

    A target of :data:`UNORDERED_TARGETS` leaves the calls out: a reorder changes no result.
    """
    target = str(target or "").lower()
    if target in REORDERING_TARGETS or not isinstance(program, A.ShaderNode):
        return
    # A program that declares a function of this name calls its own function, which every target can carry.
    declared = {getattr(function, "name", None) for function in iter_functions(program)}
    for node in program.walk():
        if not isinstance(node, A.FunctionCallNode):
            continue
        name = call_name(node)
        if name not in REORDER_THREAD_CALLS or name in declared:
            continue
        if target in HINT_REORDERING_TARGETS | UNORDERED_TARGETS and not (
            target in _STAGE_CHECKED_TARGETS and _called_outside_ray_generation(program)
        ):
            if target in UNORDERED_TARGETS:
                _leave_out_reorder_calls(program)
                return
            continue
        raise ShaderExecutionReorderingUnsupportedError(
            target, name, source_location=getattr(node, "source_location", None)
        )
