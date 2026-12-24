"""CrossGL ``gl_`` built-ins read by name that the HLSL generator has no value for.

GLSL reads built-in values as global variables (GLSL 4.60 section 7.1). HLSL has no such globals: a built-in input is
an entry parameter with a system-value semantic, or an intrinsic call. The generator and the passes before it bind
each built-in HLSL can express (an entry parameter, a helper parameter, a local, or an intrinsic such as
``IsHelperLane()``). A read of any other built-in kept its GLSL name, an identifier HLSL does not declare, so
``uint x = gl_SMIDNV;`` reached the output and DXC rejected it ("use of undeclared identifier").

:func:`refuse_unbound_hlsl_builtin_read` refuses such a read with a typed diagnostic. A name the program declares
itself (a parameter, local or global that a SPIR-V or HLSL import named after the built-in) is its own value and is
kept. Built-ins Direct3D has no counterpart for at all:

* the GL_NV_shader_sm_builtins values ``gl_SMIDNV``, ``gl_WarpIDNV``, ``gl_SMCountNV`` and ``gl_WarpsPerSMNV``:
  Direct3D exposes no streaming-multiprocessor or warp identifiers;
* GL_EXT_device_group's ``gl_DeviceIndex``: Direct3D 12 linked-node adapters give a shader no node index;
* GL_EXT_fragment_invocation_density's ``gl_FragInvocationCountEXT``;
* Metal's quad-group indices ``gl_QuadGroupID`` and ``gl_QuadGroupInvocationID``;
* GL_AMD_shader_explicit_vertex_parameter's two-weight barycentrics, whose weights ``SV_Barycentrics`` does not order
  the same way.

Any other unbound read is refused as a built-in this stage's HLSL output has no value for.
"""

from __future__ import annotations

from ..semantics.builtin_names import is_crossgl_gl_builtin
from ..stage_utils import normalize_stage_name

__all__ = ["refuse_unbound_hlsl_builtin_read"]

_SM_BUILTINS = "Direct3D exposes no streaming-multiprocessor or warp identifiers"
_AMD_BARYCENTRICS = (
    "HLSL's SV_Barycentrics has three weights and does not order them as "
    "GL_AMD_shader_explicit_vertex_parameter's two-weight barycentrics"
)

_NO_COUNTERPART = {
    "gl_smidnv": _SM_BUILTINS,
    "gl_warpidnv": _SM_BUILTINS,
    "gl_smcountnv": _SM_BUILTINS,
    "gl_warpspersmnv": _SM_BUILTINS,
    "gl_deviceindex": (
        "Direct3D 12 gives a shader no index of the adapter node it runs on"
    ),
    "gl_fraginvocationcountext": "HLSL has no fragment invocation count",
    "gl_quadgroupid": "HLSL has no index of a lane's quad group",
    "gl_quadgroupinvocationid": "HLSL has no index of a lane within its quad group",
}


def _declared(codegen, name):
    for table in ("local_variable_types", "global_variable_types"):
        if name in (getattr(codegen, table, None) or {}):
            return True
    return False


def refuse_unbound_hlsl_builtin_read(codegen, name, rendered):
    """``rendered``, after refusing a CrossGL ``gl_`` built-in that reached HLSL output under its own name."""
    if not isinstance(name, str) or rendered != name or not name[:3].lower() == "gl_":
        return rendered
    if not is_crossgl_gl_builtin(name) or _declared(codegen, name):
        return rendered
    lowered = name.lower()
    reason = _NO_COUNTERPART.get(lowered)
    if reason is None and lowered.startswith("gl_barycoord") and "amd" in lowered:
        reason = _AMD_BARYCENTRICS
    if reason is None:
        stage = normalize_stage_name(
            getattr(codegen, "current_hlsl_semantic_stage", None)
        )
        where = f"a {stage} stage" if stage else "this function"
        reason = f"HLSL output has no value for it in {where}"
    return codegen.refuse_lowering(
        f"{name}: {reason}; its name would be an undeclared HLSL identifier", "0"
    )
