GLSL, SPIR-V and WGSL output converts a value stored in a member of another type
of an HLSL structured buffer, such as `p[i].f = n` with a `float` member and an
`int` value. It stored the bits of the integer.
