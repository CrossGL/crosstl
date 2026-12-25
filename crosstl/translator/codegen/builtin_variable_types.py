"""Types of the CrossGL built-in variables, in CrossGL (GLSL) spelling.

CrossGL spells its built-in variables as GLSL does, so their types are the ones GLSL 4.60 declares (section 7.1,
"Built-In Language Variables", and the subgroup variables of GL_KHR_shader_subgroup).  An emitter that infers the
type of ``let x = gl_GlobalInvocationID.x;`` maps the type below to its own spelling instead of guessing one.
"""

CROSSGL_BUILTIN_VARIABLE_TYPES = {
    # Compute (GLSL 4.60 section 7.1.3).
    "gl_GlobalInvocationID": "uvec3",
    "gl_LocalInvocationID": "uvec3",
    "gl_WorkGroupID": "uvec3",
    "gl_NumWorkGroups": "uvec3",
    "gl_WorkGroupSize": "uvec3",
    "gl_LocalInvocationIndex": "uint",
    # Vertex (section 7.1.1); the Vulkan spellings are GL_KHR_vulkan_glsl's.
    "gl_VertexID": "int",
    "gl_InstanceID": "int",
    "gl_VertexIndex": "int",
    "gl_InstanceIndex": "int",
    "gl_DrawID": "int",
    "gl_BaseVertex": "int",
    "gl_BaseInstance": "int",
    "gl_DrawIDARB": "int",
    "gl_BaseVertexARB": "int",
    "gl_BaseInstanceARB": "int",
    # CrossGL's Direct3D vertex ID (SV_VertexID), see semantics.relative_vertex_ids.
    "gl_RelativeVertexID": "int",
    "gl_Position": "vec4",
    "gl_PointSize": "float",
    # Geometry and tessellation (sections 7.1.2 and 7.1.4).
    "gl_PrimitiveIDIn": "int",
    "gl_InvocationID": "int",
    "gl_PatchVerticesIn": "int",
    "gl_TessCoord": "vec3",
    # Fragment (section 7.1.5).
    "gl_FragCoord": "vec4",
    "gl_FrontFacing": "bool",
    "gl_PointCoord": "vec2",
    "gl_PrimitiveID": "int",
    "gl_SampleID": "int",
    "gl_SamplePosition": "vec2",
    "gl_Layer": "int",
    "gl_ViewportIndex": "int",
    "gl_HelperInvocation": "bool",
    "gl_FragDepth": "float",
    "gl_NumSamples": "int",
    # Fragment variables of GL_ARB_shader_stencil_export, GL_EXT_fragment_invocation_density,
    # GL_EXT_fragment_shading_rate and GL_NV_conservative_raster_underestimation.
    "gl_FragStencilRefARB": "int",
    "gl_FragStencilRefEXT": "int",
    "gl_FragSizeEXT": "ivec2",
    "gl_FragInvocationCountEXT": "int",
    "gl_ShadingRateEXT": "int",
    "gl_PrimitiveShadingRateEXT": "int",
    "gl_FragFullyCoveredNV": "bool",
    # Barycentric coordinates: GL_EXT_fragment_shader_barycentric, GL_NV_fragment_shader_barycentric and
    # GL_AMD_shader_explicit_vertex_parameter.
    "gl_BaryCoordEXT": "vec3",
    "gl_BaryCoordNoPerspEXT": "vec3",
    "gl_BaryCoordNV": "vec3",
    "gl_BaryCoordNoPerspNV": "vec3",
    "gl_BaryCoordNoPerspAMD": "vec2",
    "gl_BaryCoordNoPerspCentroidAMD": "vec2",
    "gl_BaryCoordNoPerspSampleAMD": "vec2",
    "gl_BaryCoordSmoothAMD": "vec2",
    "gl_BaryCoordSmoothCentroidAMD": "vec2",
    "gl_BaryCoordSmoothSampleAMD": "vec2",
    "gl_BaryCoordPullModelAMD": "vec3",
    # Views and devices (GL_EXT_multiview, GL_EXT_device_group).
    "gl_ViewIndex": "int",
    "gl_DeviceIndex": "int",
    # Subgroups (GL_KHR_shader_subgroup).
    "gl_NumSubgroups": "uint",
    "gl_SubgroupID": "uint",
    "gl_SubgroupSize": "uint",
    "gl_SubgroupInvocationID": "uint",
    "gl_SubgroupEqMask": "uvec4",
    "gl_SubgroupGeMask": "uvec4",
    "gl_SubgroupGtMask": "uvec4",
    "gl_SubgroupLeMask": "uvec4",
    "gl_SubgroupLtMask": "uvec4",
    # Ray tracing stages (GLSL_EXT_ray_tracing section 7.1); gl_PrimitiveID and gl_InstanceID keep their types.
    "gl_LaunchIDEXT": "uvec3",
    "gl_LaunchSizeEXT": "uvec3",
    "gl_InstanceCustomIndexEXT": "int",
    "gl_GeometryIndexEXT": "int",
    "gl_WorldRayOriginEXT": "vec3",
    "gl_WorldRayDirectionEXT": "vec3",
    "gl_ObjectRayOriginEXT": "vec3",
    "gl_ObjectRayDirectionEXT": "vec3",
    "gl_RayTminEXT": "float",
    "gl_RayTmaxEXT": "float",
    "gl_HitTEXT": "float",
    "gl_IncomingRayFlagsEXT": "uint",
    "gl_HitKindEXT": "uint",
    "gl_CullMaskEXT": "uint",
    "gl_ObjectToWorldEXT": "mat4x3",
    "gl_WorldToObjectEXT": "mat4x3",
    "gl_ObjectToWorld3x4EXT": "mat3x4",
    "gl_WorldToObject3x4EXT": "mat3x4",
}


def crossgl_builtin_variable_type(name):
    """The CrossGL type of built-in variable ``name``, or ``None`` if it is not one."""
    if not isinstance(name, str):
        return None
    return CROSSGL_BUILTIN_VARIABLE_TYPES.get(name)


# The element types of the built-in arrays (GLSL 4.60 sections 7.1.1 to 7.1.5).
_ARRAY_ELEMENT_TYPES = {
    "gl_ClipDistance": "float",
    "gl_CullDistance": "float",
    "gl_TessLevelOuter": "float",
    "gl_TessLevelInner": "float",
    "gl_SampleMask": "int",
    "gl_SampleMaskIn": "int",
}


def crossgl_builtin_array_element_type(array):
    """The element type of the built-in array ``array`` names, as itself or as ``gl_in[i].gl_ClipDistance``."""
    name = getattr(array, "member", None) or getattr(array, "name", None)
    return _ARRAY_ELEMENT_TYPES.get(name) if isinstance(name, str) else None


def crossgl_builtin_member_type(expression):
    """The type of a member of the built-in ``gl_PerVertex`` block, as in ``gl_in[i].gl_Position``."""
    name = expression.member
    if isinstance(name, str) and name.startswith("gl_"):
        return crossgl_builtin_variable_type(name)
    return None
