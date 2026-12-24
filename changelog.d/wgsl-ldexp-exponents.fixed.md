WGSL output lowers `ldexp` whose exponent is a float, as HLSL's is, to
`x * exp2(e)`, and converts an unsigned exponent or a scalar one next to a
vector to WGSL's `i32` shape. It used to copy the call, which WGSL compilers
reject (#5619).
