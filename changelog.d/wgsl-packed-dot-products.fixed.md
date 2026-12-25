WGSL output converts the operands and the result of `dot4add_i8packed` and `dot4add_u8packed` where the shader mixes
signed and unsigned numbers, which WGSL refuses to do implicitly.
