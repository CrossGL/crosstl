"""GLSL lowering of HLSL shader execution reordering: ``dx::MaybeReorderThread(hint, bits)``.

HLSL Shader Model 6.9 (DirectX Raytracing 1.2, "Shader Execution Reordering") lets a ray generation shader ask the
scheduler to regroup the threads of a wave around a coherence hint, ``dx::MaybeReorderThread(uint CoherenceHint,
uint NumCoherenceHintBitsFromLSB)``, where only the given number of low bits of the hint count. CrossGL spells the
call the way HLSL does.

GL_EXT_shader_invocation_reorder declares the same operation for GLSL 4.60 ray generation shaders, ``void
reorderThreadEXT(uint hint, uint bits)``, with the same meaning of both operands; glslang compiles it to SPIR-V's
``OpReorderThreadWithHintEXT``. The GLSL generator therefore writes ``reorderThreadEXT(hint, bits)`` and requests the
extension. The call only reorders invocations, so it changes no value the shader computes.

:mod:`..semantics.glsl_hit_objects` has written the overloads that take a ``dx::HitObject``, and the hit objects
themselves, as GLSL's functions; they need the same extension. Both the HLSL operation and the GLSL function exist in ray
generation shaders only, so a call reachable from any other stage is refused.
"""

from __future__ import annotations

from ..ast import FunctionCallNode
from ..semantics.glsl_hit_objects import names_glsl_hit_object
from ..unhandled import UNHANDLED
from .stage_utils import collect_stage_entry_records, normalize_stage_name

__all__ = [
    "INVOCATION_REORDER_EXTENSION",
    "REORDER_THREAD_CALL",
    "generate_invocation_reorder_call",
    "invocation_reorder_extension_lines",
]

REORDER_THREAD_CALL = "dx::MaybeReorderThread"
INVOCATION_REORDER_EXTENSION = "GL_EXT_shader_invocation_reorder"
_HINT_ARGUMENT_COUNT = 2
_RAY_GENERATION_STAGES = frozenset({"ray_generation", "raygeneration"})


def _is_reorder_call(codegen, node):
    return (
        isinstance(node, FunctionCallNode)
        and codegen.function_call_name(node) == REORDER_THREAD_CALL
        and REORDER_THREAD_CALL not in codegen.function_return_types
    )


def _contains_reorder_call(codegen, function):
    return any(
        _is_reorder_call(codegen, node)
        for node in codegen.walk_ast(getattr(function, "body", []))
    )


def _functions_by_name(ast):
    functions = {}
    candidates = list(getattr(ast, "functions", []) or [])
    for stage in (getattr(ast, "stages", {}) or {}).values():
        candidates.extend(getattr(stage, "local_functions", []) or [])
    for function in candidates:
        name = getattr(function, "name", None)
        if name:
            functions.setdefault(name, []).append(function)
    return functions


def _reordering_stages(codegen, ast, target_stage):
    """The normalized names of the stages, in entry order, whose entry or a function it reaches reorders."""
    functions = _functions_by_name(ast)
    stages = []
    entries = collect_stage_entry_records(
        ast, target_stage, codegen.combined_stage_entry_types()
    )
    for _entry_id, stage_name, function in entries:
        reached = [function]
        for name in sorted(codegen.entry_reachable_function_names(ast, function)):
            reached.extend(functions.get(name, ()))
        if any(_contains_reorder_call(codegen, candidate) for candidate in reached):
            normalized = normalize_stage_name(stage_name)
            if normalized not in stages:
                stages.append(normalized)
    return stages


def invocation_reorder_extension_lines(codegen, ast, target_stage=None):
    """The ``#extension`` line a reordering ray generation stage needs; refuse a reorder in any other stage."""
    stages = _reordering_stages(codegen, ast, target_stage)
    if not stages and any(
        names_glsl_hit_object(node) for node in codegen.walk_ast(ast)
    ):
        stages = ["raygeneration"]
    if not stages:
        return []
    others = [stage for stage in stages if stage not in _RAY_GENERATION_STAGES]
    if others:
        codegen.refuse_lowering(
            f"OpenGL cannot translate {REORDER_THREAD_CALL} in the {', '.join(others)} stage: HLSL shader execution "
            "reordering and GL_EXT_shader_invocation_reorder's reorderThreadEXT exist in ray generation shaders only"
        )
        return []
    if INVOCATION_REORDER_EXTENSION in codegen.glsl_preprocessor_extensions(ast):
        return []
    return [f"#extension {INVOCATION_REORDER_EXTENSION} : require"]


def generate_invocation_reorder_call(codegen, expr, func_name):
    """``reorderThreadEXT(hint, bits)`` for the hint overload; refuse another number of arguments; else ``UNHANDLED``."""
    if (
        func_name != REORDER_THREAD_CALL
        or REORDER_THREAD_CALL in codegen.function_return_types
    ):
        return UNHANDLED
    args = list(getattr(expr, "args", None) or [])
    if len(args) != _HINT_ARGUMENT_COUNT:
        return codegen.refuse_lowering(
            f"OpenGL cannot translate the {len(args)}-argument {REORDER_THREAD_CALL} overload: "
            "GL_EXT_shader_invocation_reorder has no such overload"
        )
    hint, bits = (codegen.generate_expression(arg) for arg in args)
    return f"reorderThreadEXT({hint}, {bits})"
