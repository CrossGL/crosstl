"""Refuse a CrossGL ``gl_`` built-in that reaches a Slang expression without a binding.

The Slang generator binds a stage's built-in inputs where the entry point reads them: as a parameter carrying a
system value (``uint gl_VertexID : SV_VertexID``, slang_stage_parameters), or through an intrinsic alias
(``gl_LaunchIDEXT`` -> ``DispatchRaysIndex()``). A built-in with neither, such as ``gl_SamplePosition`` (Slang's
``GetRenderTargetSamplePosition`` is HLSL-only: slangc refuses it for SPIR-V) or NVIDIA's ``gl_SMIDNV``, fell through
to the plain identifier and was written verbatim, an undefined identifier slangc rejects (E30015). Such a read is
refused here, naming the built-in. A name the program declares itself, as a variable, parameter or member, is no
built-in read.
"""

from __future__ import annotations

from ..ast import FunctionCallNode, IdentifierNode
from ..semantics.builtin_names import CROSSGL_GL_BUILTIN_NAMES
from .ast_walk import walk_ast_values

# Why Slang has no value for these, where a more specific reason than "no system value" helps the reader.
_REASONS = {
    "gl_SamplePosition": (
        "Slang's GetRenderTargetSamplePosition is HLSL-only (slangc refuses it for SPIR-V)"
    ),
    "gl_SMIDNV": "Slang has no streaming-multiprocessor id (GL_NV_shader_sm_builtins)",
    "gl_SMCountNV": (
        "Slang has no streaming-multiprocessor count (GL_NV_shader_sm_builtins)"
    ),
    "gl_WarpIDNV": "Slang has no warp id (GL_NV_shader_sm_builtins)",
    "gl_WarpsPerSMNV": (
        "Slang has no warps-per-multiprocessor count (GL_NV_shader_sm_builtins)"
    ),
}


def declared_builtin_names(ast):
    """The ``gl_`` built-in names ``ast`` declares itself (variables, parameters, members), sorted."""
    names = set()
    for value in walk_ast_values(ast):
        if isinstance(value, (IdentifierNode, FunctionCallNode)):
            continue
        name = getattr(value, "name", None)
        if isinstance(name, str) and name in CROSSGL_GL_BUILTIN_NAMES:
            names.add(name)
    return frozenset(names)


def _bound_by_entry(codegen, name):
    shader_type = getattr(codegen, "current_shader_type", None)
    if not shader_type:
        return False
    for role in (None, "patch_constant"):
        if name in codegen.slang_implicit_stage_parameter_candidates(shader_type, role):
            return True
    return False


def slang_unbound_builtin_refusal(codegen, name):
    """Record a refusal and return its placeholder when ``name`` is a built-in Slang output would leave undefined.

    Returns ``None`` when ``name`` is no CrossGL built-in, or the program or the entry point binds it.
    """
    if name not in CROSSGL_GL_BUILTIN_NAMES:
        return None
    if name in (getattr(codegen, "slang_declared_builtin_names", None) or ()):
        return None
    if name in codegen.variable_types or name in codegen.local_variable_types:
        return None
    if _bound_by_entry(codegen, name):
        return None
    reason = _REASONS.get(name, "Slang has no system value or intrinsic for it")
    where = (
        f"a {codegen.current_shader_type} entry point"
        if getattr(codegen, "current_shader_type", None)
        else "a helper function"
    )
    return codegen.refuse_lowering(
        f"Slang output cannot read the built-in {name} in {where}: {reason}, and writing the name would leave "
        "an undefined identifier",
        "0",
    )
