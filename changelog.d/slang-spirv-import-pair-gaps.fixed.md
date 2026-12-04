Slang input reads `IsHelperLane()` as `gl_HelperInvocation`, as the HLSL importer does. SPIR-V input no longer wraps a
texture selected with a non-uniform index in a second `nonuniformEXT(...)` when glslang or DXC decorates the loaded
image `NonUniform` too, so SPIR-V to HLSL and Slang translate it. Slang output writes a component of a sample, such as
`textureLod(...)[0]`, assigned to a `float`.
