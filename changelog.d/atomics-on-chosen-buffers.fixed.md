- Atomic operations through a pointer that points into one of several buffers, `atomic_load_explicit(&slot[i], ...)`
  with `slot = done ? inclusive : aggregates` as in PyTorch's `ScanKernel.metal`, are written for HLSL, GLSL, SPIR-V,
  WGSL, Slang and Rust. They were refused.
- A signed minimum, maximum or compare-exchange on an unsigned buffer (`(device atomic_int*)words`) is written there too.
