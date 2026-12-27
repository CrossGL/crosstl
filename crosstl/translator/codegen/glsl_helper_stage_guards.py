"""Stage guards for the helper functions of a combined GLSL program.

A program with several stages is emitted as one GLSL file whose stage-specific parts sit under the stage's macro
(``#ifdef GL_FRAGMENT_SHADER``), and the file is compiled once per stage. Helper functions used to be emitted
unguarded, so every stage compiled every helper. A helper that only a fragment entry point calls may use operations
GLSL allows in fragment shaders only: derivatives (``fwidth``), implicit-level-of-detail sampling with a clamp
(``textureClampARB``, GL_ARB_sparse_texture_clamp) or ``discard``. The vertex compile then rejected the file with
``no matching overloaded function found``, although no vertex entry point calls the helper.

Each helper is now guarded by the macros of the stages whose entry points reach it, when those are not all the
stages of the file. A helper that no entry point reaches, or that every stage reaches, stays unguarded. Prototypes
stay unguarded: an uncalled prototype without a definition is valid GLSL (GLSL 4.60 section 6.1).
A payload or hit attribute variable is guarded by the stages that use it: other stages may not declare one.
"""

from __future__ import annotations

import re

from ..ast import IdentifierNode
from .stage_utils import collect_stage_entry_records, normalize_stage_name

__all__ = [
    "glsl_helper_stage_macros",
    "guarded_global_declaration",
    "wrap_glsl_helper_stage_guard",
]

_HIT_STAGES = ("ray_any_hit", "ray_closest_hit")
_CALLING_STAGES = ("ray_generation", "ray_closest_hit", "ray_miss")
# The stages that may declare a variable of each storage qualifier (GL_EXT_ray_tracing, GL_EXT_mesh_shader).
_PAYLOAD_STAGES = {
    "rayPayloadEXT": _CALLING_STAGES,
    "rayPayloadInEXT": (*_HIT_STAGES, "ray_miss"),
    "hitAttributeEXT": (*_HIT_STAGES, "ray_intersection"),
    "callableDataEXT": (*_CALLING_STAGES, "ray_callable"),
    "callableDataInEXT": ("ray_callable",),
    "taskPayloadSharedEXT": ("task", "amplification", "object", "mesh"),
}
_PAYLOAD = re.compile(rf"^[^/\n]*\b({'|'.join(_PAYLOAD_STAGES)})\b", re.MULTILINE)


def glsl_helper_stage_macros(codegen, ast) -> dict:
    """``{helper name: stage guard macros}`` for the helpers some, but not all, stages of ``ast`` reach."""
    if not getattr(codegen, "emit_stage_guards", False):
        return {}
    records = collect_stage_entry_records(
        ast, None, codegen.combined_stage_entry_types()
    )
    all_macros = {codegen.glsl_stage_guard_macro(stage) for _, stage, _ in records}
    if None in all_macros or len(all_macros) < 2:
        return {}
    reached = {}
    for _id, stage, function in records:
        macro = codegen.glsl_stage_guard_macro(stage)
        for name in codegen.reachable_function_names(ast, [function]):
            reached.setdefault(name, set()).add(macro)
    return {
        name: tuple(sorted(macros))
        for name, macros in reached.items()
        if macros != all_macros
    }


def wrap_glsl_helper_stage_guard(codegen, code, func, helper_macros) -> str:
    """``code`` for the helper ``func``, guarded by the macros of the stages that reach it."""
    macros = helper_macros.get(getattr(func, "name", None)) if code else None
    if not macros or getattr(codegen, "current_target_stage", None) is not None:
        return code
    return _guarded(code, macros)


def guarded_global_declaration(codegen, ast, node, text, value_type, layout_type):
    """The declaration of the global ``node``, guarded by the stages that use it when it is a payload or hit data."""
    declaration = codegen.generate_global_variable_declaration(
        node, text, value_type, mapped_type_for_layout=layout_type
    )
    payload = _PAYLOAD.search(declaration)
    if payload is None or not getattr(codegen, "emit_stage_guards", False):
        return declaration
    records = collect_stage_entry_records(
        ast, None, codegen.combined_stage_entry_types()
    )
    stages = {normalize_stage_name(stage) for _, stage, _ in records}
    allowed = stages.intersection(_PAYLOAD_STAGES[payload[1]])
    using = {
        normalize_stage_name(stage)
        for _, stage, function in records
        if _uses(codegen, ast, function, node.name)
    }
    allowed = {codegen.glsl_stage_guard_macro(s) for s in allowed & using or allowed}
    if not allowed or allowed == {codegen.glsl_stage_guard_macro(s) for s in stages}:
        return declaration
    return _guarded(declaration, sorted(allowed))


def _uses(codegen, ast, entry, name):
    """Whether ``entry`` or a function that it reaches names ``name``."""
    reached = codegen.reachable_function_names(ast, [entry])
    functions = [f for f in ast.functions if f.name in reached]
    return any(
        isinstance(node, IdentifierNode) and node.name == name
        for function in (entry, *functions)
        for node in codegen.walk_ast(function)
    )


def _guarded(code, macros):
    if not code.endswith("\n"):
        code += "\n"
    if len(macros) == 1:
        return f"#ifdef {macros[0]}\n{code}#endif\n"
    condition = " || ".join(f"defined({macro})" for macro in macros)
    return f"#if {condition}\n{code}#endif\n"
