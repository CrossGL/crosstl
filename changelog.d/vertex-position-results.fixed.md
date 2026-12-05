SPIR-V, WGSL and Slang output write the `vec4` result of a vertex entry (and, in SPIR-V and Slang, of a
tessellation-evaluation or domain entry) that has no semantic as the position, as GLSL, HLSL and Metal output do. A
Metal vertex function's `float4` result is its position, so Metal vertex and post-tessellation vertex shaders
translated to SPIR-V stored it to a user output at location 0, WGSL wrote `-> vec4<f32>` without the
`@builtin(position)` that naga requires, and Slang wrote no `SV_Position` for a domain shader.
