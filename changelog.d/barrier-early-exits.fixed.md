Kernels in which some invocations return before a workgroup barrier keep every invocation in step with it in HLSL, GLSL, SPIR-V, WGSL, Slang, OpenCL C and Rust output. Such barriers were undefined there, and Chromium's WGSL compiler refused them.
WGSL and SPIR-V output accept a barrier in a helper function that nothing calls, as an included header leaves them.
