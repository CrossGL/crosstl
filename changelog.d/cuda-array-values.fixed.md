CUDA and HIP output copies an array parameter that a function changes without returning it, so the caller's array keeps its values as it does in GLSL, HLSL and WGSL.
