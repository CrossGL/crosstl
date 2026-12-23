"""HLSL for a fragment shader's ``gl_SamplePosition``, read by name in the entry point or a helper.

``gl_SamplePosition`` is the position of the sample being shaded inside its pixel, each component in [0, 1], with the
pixel centre at (0.5, 0.5) (GLSL 4.60 section 7.1.5; SPIR-V ``BuiltIn SamplePosition``). Reading it, like reading
``gl_SampleID``, makes the shader run once per sample. HLSL has no system value for it. Shader Model 4.1's
``GetRenderTargetSamplePosition(int index)`` returns the position of sample ``index`` of the bound render target as
an offset from the pixel centre, so the GLSL value is that offset plus 0.5, at the index of the sample being shaded,
``SV_SampleIndex``, which likewise makes the pixel shader run per sample. The standard Direct3D sample patterns and
the Vulkan standard sample locations agree under that shift (4 samples: D3D offsets (-2, -6)/16 ... and Vulkan
(0.375, 0.125) ...); a render target without multisampling gives offset 0 and so (0.5, 0.5), as GLSL does.

The generator emitted the GLSL name verbatim, an undeclared identifier. Now the fragment entry point reads the
sample index through ``SV_SampleIndex``, reusing an input that already carries it (DXC rejects a second one:
"Parameter with semantic SV_SampleIndex has overlapping semantic index at 0"), and helpers that read the position take
it as a trailing ``float2`` parameter, like ``gl_FragCoord``. DXIL allows ``GetRenderTargetSamplePosition`` only in
pixel shaders; in any other stage the name stays refused (:mod:`.hlsl_builtin_name_reads`).
"""

from __future__ import annotations

__all__ = [
    "HLSL_SAMPLE_POSITION",
    "hlsl_explicit_sample_position",
    "hlsl_sample_position_prologue",
]

HLSL_SAMPLE_POSITION = "gl_SamplePosition"


def _position(codegen, sample_index):
    if codegen.target_profile == "dx10":
        return codegen.refuse_lowering(
            "gl_SamplePosition: GetRenderTargetSamplePosition() requires Shader Model 4.1, "
            "which DirectX profile dx10 does not provide",
            "float2(0.5, 0.5)",
        )
    return f"(GetRenderTargetSamplePosition(int({sample_index})) + 0.5)"


def hlsl_explicit_sample_position(codegen, parameters):
    """The sample position read through an entry input that already carries ``SV_SampleIndex``, or ``None``."""
    for parameter in parameters or []:
        name = getattr(parameter, "name", None)
        if not name:
            continue
        semantic = codegen.hlsl_canonical_semantic(
            codegen.semantic_from_node(parameter)
        )
        if str(semantic or "").lower() == "sv_sampleindex":
            return _position(codegen, name)
        member = codegen.hlsl_struct_member_with_semantic(parameter, "SV_SampleIndex")
        if member is not None:
            return _position(codegen, f"{name}.{member}")
    return None


def hlsl_sample_position_prologue(codegen, sample_index, reserved_names):
    """``(local, its type, declaration)`` that holds the sample position read from ``sample_index``."""
    local = codegen.hlsl_unique_local_identifier(
        "_crossglSamplePosition", reserved_names
    )
    reserved_names.add(local)
    return local, "float2", f"float2 {local} = {_position(codegen, sample_index)};"
