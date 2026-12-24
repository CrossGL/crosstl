Slang output declares an HLSL structured buffer whose elements std430 would place differently, such as
`RWStructuredBuffer<float3>`, with `ScalarDataLayout`, so slangc keeps the HLSL offsets in SPIR-V and GLSL too. Slang
input reads the layout argument of a structured buffer.
