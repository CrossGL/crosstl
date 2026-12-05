CUDA and HIP output computes `sign` of a `half` and `abs` and `sign` of an
`f16vec3` or `f16vec4` in `float` and narrows the result with `__float2half`.
CrossTL used to call `abs` on each `__half` component and compare it with a
literal, which nvcc rejects as ambiguous.
