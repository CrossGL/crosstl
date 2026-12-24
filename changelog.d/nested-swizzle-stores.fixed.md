A store through a swizzle of a swizzle, `v.zyx.xy = value`, or through an element of one, `v.zyx[i] = value`, reaches
the vector on every target. CUDA, HIP, Rust and Mojo output stored into a temporary vector and lost the value, WGSL
output was invalid, and SPIR-V output refused it.
