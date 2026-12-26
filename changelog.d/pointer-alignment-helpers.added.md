CUDA kernels that ask for the alignment of a pointer through a helper with a `const void *` parameter, as candle's `is_aligned_16`, translate to HLSL, GLSL, SPIR-V, WGSL and Slang.
