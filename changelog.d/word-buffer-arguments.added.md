- Elements of buffers that are stored as 32-bit words, such as `particles[i].velocity` of an HLSL structured buffer in
  GLSL, SPIR-V, WGSL, CUDA, HIP, Mojo or Rust output, can be passed to `out` and `inout` parameters. They were refused.
  WGSL output accepts `modf` and `frexp` of a value from a bit cast.
