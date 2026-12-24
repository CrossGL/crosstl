Rust output treats CrossGL's `float3`-style vector names, which SPIR-V input uses, as `vec3`. It refused stage
built-ins declared as `float4 gl_Position` and storage buffers of `float3`.
