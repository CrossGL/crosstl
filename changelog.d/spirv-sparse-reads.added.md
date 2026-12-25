Sparse texture reads in SPIR-V input (`OpImageSparse*`) are read as CrossGL's residency queries, so they reach GLSL, HLSL, Metal, Slang and SPIR-V output. Every target refused them before.
