"""``gl_`` names a CrossGL function body may read or write without declaring them.

GLSL reserves every identifier that starts with ``gl_`` (GLSL 4.60 section 3.7, "Identifiers"), and CrossGL names
its built-in values with them. :mod:`.declared_identifiers` used to accept any such name as a built-in, so a name
CrossGL does not define reached the generators, which do not know it either and copy it into their output:
``float r = gl_CurrentRayTimeNV;`` came out unchanged in HLSL, MSL, Slang and GLSL (without the extension that
declares it), and SPIR-V output refused it only as an unknown variable. :func:`is_gl_identifier` is the set a
body may name instead:

* the built-in values of :data:`~.builtin_names.CROSSGL_GL_BUILTIN_NAMES`, in any letter case, as attributes may
  name them;
* the rest of GLSL's built-in variables (GLSL 4.60 sections 7.1 to 7.4, the ``builtin-variable`` items of
  ``tests/conformance/inventory/data/glsl.json`` that are no built-in value): the implementation-dependent
  constants, the depth range uniform, the ``gl_in``/``gl_out`` per-vertex arrays and the bounding box output of
  GL_EXT_primitive_bounding_box;
* the constants and arrays of the GLSL extensions the importers read: the scopes and semantics of
  GL_KHR_memory_scope_semantics, the shading-rate flags of GL_EXT_fragment_shading_rate, the per-vertex and
  per-primitive output arrays of GL_EXT_mesh_shader and GL_NV_mesh_shader, the fully covered input of
  GL_NV_conservative_raster_underestimation, the ray state of GL_NV_ray_tracing (whose launch values are
  built-in values), GL_OVR_multiview2's view index and the framebuffer fetch values of
  GL_ARM_shader_framebuffer_fetch and its depth-stencil form. Ray flags, hit kinds and ray query constants are
  checked by their own tables in :mod:`.declared_identifiers`.

Whether a target can express a name of this set is left to its generator.
"""

from __future__ import annotations

from .builtin_names import is_crossgl_gl_builtin

__all__ = ["GLSL_BUILTIN_STATE_NAMES", "GLSL_EXTENSION_IDENTIFIERS", "is_gl_identifier"]


def _names(text):
    return frozenset(text.split())


# GLSL 4.60 built-in variables that are no CrossGL built-in value: sections 7.1 (gl_in, gl_out, gl_PerVertex and
# GL_EXT_primitive_bounding_box's gl_BoundingBox), 7.3 (constants) and 7.4 (uniform state). Kept equal to the
# inventory by tests/test_translator/test_gl_identifiers.py.
GLSL_BUILTIN_STATE_NAMES = _names("""
gl_BoundingBox gl_DepthRange gl_DepthRangeParameters gl_PerVertex gl_in gl_out
gl_MaxAtomicCounterBindings gl_MaxAtomicCounterBufferSize gl_MaxClipDistances gl_MaxCombinedAtomicCounterBuffers
gl_MaxCombinedAtomicCounters gl_MaxCombinedClipAndCullDistances gl_MaxCombinedImageUniforms
gl_MaxCombinedImageUnitsAndFragmentOutputs gl_MaxCombinedShaderOutputResources gl_MaxCombinedTextureImageUnits
gl_MaxComputeAtomicCounterBuffers gl_MaxComputeAtomicCounters gl_MaxComputeImageUniforms
gl_MaxComputeTextureImageUnits gl_MaxComputeUniformComponents gl_MaxComputeWorkGroupCount
gl_MaxComputeWorkGroupSize gl_MaxCullDistances gl_MaxDrawBuffers gl_MaxFragmentAtomicCounterBuffers
gl_MaxFragmentAtomicCounters gl_MaxFragmentImageUniforms gl_MaxFragmentInputComponents gl_MaxFragmentInputVectors
gl_MaxFragmentUniformComponents gl_MaxFragmentUniformVectors gl_MaxGeometryAtomicCounterBuffers
gl_MaxGeometryAtomicCounters gl_MaxGeometryImageUniforms gl_MaxGeometryInputComponents
gl_MaxGeometryOutputComponents gl_MaxGeometryOutputVertices gl_MaxGeometryTextureImageUnits
gl_MaxGeometryTotalOutputComponents gl_MaxGeometryUniformComponents gl_MaxGeometryVaryingComponents
gl_MaxImageSamples gl_MaxImageUnits gl_MaxInputAttachments gl_MaxPatchVertices gl_MaxProgramTexelOffset
gl_MaxSamples gl_MaxTessControlAtomicCounterBuffers gl_MaxTessControlAtomicCounters
gl_MaxTessControlImageUniforms gl_MaxTessControlInputComponents gl_MaxTessControlOutputComponents
gl_MaxTessControlTextureImageUnits gl_MaxTessControlTotalOutputComponents gl_MaxTessControlUniformComponents
gl_MaxTessEvaluationAtomicCounterBuffers gl_MaxTessEvaluationAtomicCounters gl_MaxTessEvaluationImageUniforms
gl_MaxTessEvaluationInputComponents gl_MaxTessEvaluationOutputComponents gl_MaxTessEvaluationTextureImageUnits
gl_MaxTessEvaluationUniformComponents gl_MaxTessGenLevel gl_MaxTessPatchComponents gl_MaxTextureImageUnits
gl_MaxTransformFeedbackBuffers gl_MaxTransformFeedbackInterleavedComponents gl_MaxVaryingComponents
gl_MaxVaryingVectors gl_MaxVertexAtomicCounterBuffers gl_MaxVertexAtomicCounters gl_MaxVertexAttribs
gl_MaxVertexImageUniforms gl_MaxVertexOutputComponents gl_MaxVertexOutputVectors gl_MaxVertexTextureImageUnits
gl_MaxVertexUniformComponents gl_MaxVertexUniformVectors gl_MaxViewports gl_MinProgramTexelOffset
""")

GLSL_EXTENSION_IDENTIFIERS = _names("""
gl_ScopeCrossDevice gl_ScopeDevice gl_ScopeWorkgroup gl_ScopeSubgroup gl_ScopeInvocation gl_ScopeQueueFamily
gl_ScopeShaderCallEXT gl_StorageSemanticsNone gl_StorageSemanticsBuffer gl_StorageSemanticsShared
gl_StorageSemanticsImage gl_StorageSemanticsOutput gl_SemanticsRelaxed gl_SemanticsAcquire gl_SemanticsRelease
gl_SemanticsAcquireRelease gl_SemanticsMakeAvailable gl_SemanticsMakeVisible gl_SemanticsVolatile
gl_ShadingRateFlag2VerticalPixelsEXT gl_ShadingRateFlag4VerticalPixelsEXT gl_ShadingRateFlag2HorizontalPixelsEXT
gl_ShadingRateFlag4HorizontalPixelsEXT
gl_MeshVerticesEXT gl_MeshPrimitivesEXT gl_MeshVerticesNV gl_MeshPrimitivesNV gl_FragFullyCoveredNV
gl_WorldRayOriginNV gl_WorldRayDirectionNV gl_ObjectRayOriginNV gl_ObjectRayDirectionNV gl_RayTminNV gl_RayTmaxNV
gl_HitTNV gl_HitKindNV gl_IncomingRayFlagsNV gl_InstanceCustomIndexNV gl_ObjectToWorldNV gl_WorldToObjectNV
gl_ViewID_OVR gl_LastFragColorARM gl_LastFragDepthARM
""")

_LOWERED = frozenset(
    name.lower() for name in GLSL_BUILTIN_STATE_NAMES | GLSL_EXTENSION_IDENTIFIERS
)


def is_gl_identifier(name) -> bool:
    """Whether a function body may name ``name``, which starts with ``gl_``, without declaring it."""
    return is_crossgl_gl_builtin(name) or str(name or "").lower() in _LOWERED
