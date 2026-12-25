A `half` multiplied by `M_SQRT1_2_F` or another `M_..._F` constant is a `float` product in GLSL output, which rounded it to `half`. SPIR-V, WGSL and Slang output refused it.
