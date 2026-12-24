`++` and `--` of a matrix, a matrix column, a float vector or a swizzle now translate to HLSL, SPIR-V, Slang and WGSL
that the target's compiler accepts. A WGSL vertex shader can write one column or element of a matrix output
(`frame[0] = tangent;`), and HLSL that writes part of a matrix column (`m[3].xyz = p;`) also compiles to SPIR-V with
DXC.
