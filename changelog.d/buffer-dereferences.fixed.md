GLSL, HLSL, Rust, Slang, SPIR-V and WGSL output write C's pointer notation on
buffers and arrays (`*(out + i)`, `params->count`, `(data + n)[i]`) as
indexing. SPIR-V refused it, and the other outputs did not compile.
