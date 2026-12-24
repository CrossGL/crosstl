GLSL sources that rely on implicit conversions in built-in calls, such as
`sqrt(n)`, `pow(2, x)` and `max(n, 0.5)` with an `int` n, and on
`int(gl_GlobalInvocationID)` translate to SPIR-V, Rust, CUDA, HIP, Mojo and
OpenCL C.
