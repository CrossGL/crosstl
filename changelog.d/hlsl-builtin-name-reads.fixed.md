HLSL output reads a fragment shader's `gl_SamplePosition` as `GetRenderTargetSamplePosition(SV_SampleIndex) + 0.5`,
in the entry point and in the helpers it calls, reusing an input that already carries `SV_SampleIndex`. Any other
CrossGL `gl_` built-in the generator has no value for, such as `gl_SMIDNV`, `gl_DeviceIndex` or the AMD
barycentrics, is now refused instead of being written under its GLSL name, an undeclared HLSL identifier.
