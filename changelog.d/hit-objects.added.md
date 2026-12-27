- Hit objects of shader execution reordering (`dx::HitObject` in HLSL Shader Model 6.9) translate to SPIR-V
  (`SPV_EXT_shader_invocation_reorder`), GLSL (`GL_EXT_shader_invocation_reorder`) and Slang. They are read from Slang's
  `HitObject`, from SPIR-V in the EXT and NV forms, and from GLSL with the names of `GL_NV_shader_invocation_reorder` too.
