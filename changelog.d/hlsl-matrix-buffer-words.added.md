- HLSL and Slang structured buffers whose elements hold a `float` matrix beside a `float3`, or a `float3x3` itself, are
  translated to GLSL, SPIR-V, WGSL, CUDA, HIP, Mojo and Rust with the bytes that HLSL reads and writes. They were
  refused.
