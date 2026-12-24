"""Refuse a CrossGL ``gl_`` built-in that reaches a WGSL expression without a binding.

The WGSL generator binds the stage inputs WGSL has (``@builtin(front_facing)``, ``@builtin(sample_index)``, the
compute and subgroup ids; WGSL section 13.3.1.1) where they are read, and rewrites the outputs it writes. A built-in
WGSL has no value for fell through to the plain identifier and was written verbatim: ``var x: i32 =
gl_BaseInstance;`` is an undeclared name that naga and Tint reject. Such a read is refused here, naming the built-in.
A name the program declares itself, as a local, parameter, module variable or uniform member, is no built-in read.
"""

from __future__ import annotations

from ..refusals import WGSLRefusal
from ..semantics.builtin_names import CROSSGL_GL_BUILTIN_NAMES

# Why WGSL has no value for these, where a more specific reason than "no built-in" helps the reader.
_REASONS = {
    "gl_BaseVertex": (
        "WGSL has no base-vertex built-in; @builtin(vertex_index) already includes the base"
    ),
    "gl_BaseVertexARB": (
        "WGSL has no base-vertex built-in; @builtin(vertex_index) already includes the base"
    ),
    "gl_BaseInstance": (
        "WGSL has no base-instance built-in; @builtin(instance_index) already includes the base"
    ),
    "gl_BaseInstanceARB": (
        "WGSL has no base-instance built-in; @builtin(instance_index) already includes the base"
    ),
    "gl_DrawID": "WGSL has no draw-index built-in (WebGPU has no multi-draw)",
    "gl_DrawIDARB": "WGSL has no draw-index built-in (WebGPU has no multi-draw)",
    "gl_PointCoord": (
        "WebGPU draws a point as one pixel and WGSL has no point-sprite coordinate"
    ),
    "gl_PointSize": "WebGPU draws a point as one pixel and WGSL has no point size",
    "gl_SamplePosition": "WGSL has no sample-position built-in",
    "gl_SMIDNV": "WGSL has no streaming-multiprocessor id (GL_NV_shader_sm_builtins)",
    "gl_SMCountNV": (
        "WGSL has no streaming-multiprocessor count (GL_NV_shader_sm_builtins)"
    ),
    "gl_WarpIDNV": "WGSL has no warp id (GL_NV_shader_sm_builtins)",
    "gl_WarpsPerSMNV": (
        "WGSL has no warps-per-multiprocessor count (GL_NV_shader_sm_builtins)"
    ),
}


def _declared(codegen, name):
    if codegen.is_local_identifier(name) or codegen.value_type(name) is not None:
        return True
    if any(name in aliases for aliases in codegen._identifier_alias_scopes):
        return True
    return (
        name in codegen._module_identifier_names
        or name in codegen._module_variable_types
        or name in codegen._cbuffer_member_accesses
    )


def refuse_unbound_wgsl_builtin(codegen, name):
    """Raise :class:`WGSLRefusal` when ``name`` is a CrossGL built-in the WGSL output would leave undeclared."""
    if name not in CROSSGL_GL_BUILTIN_NAMES or _declared(codegen, name):
        return
    reason = _REASONS.get(name, "WGSL has no built-in value for it")
    raise WGSLRefusal(
        f"WGSL output cannot read the built-in {name}: {reason}, and writing the name would leave an "
        "undeclared identifier"
    )
