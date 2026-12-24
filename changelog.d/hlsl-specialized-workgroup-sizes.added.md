A workgroup dimension that a specialization constant sets, GLSL's
`local_size_x_id` or a named WGSL `@workgroup_size` argument, translates to HLSL,
which refused it. `numthreads`, array sizes and `gl_WorkGroupSize` name one
`static const` with the constant's default, so a host that compiles a variant
changes them together. HLSL constants may also be computed from
`gl_WorkGroupSize`.
