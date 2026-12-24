WGSL output accepts more Metal kernels: `fabs`, a `simd_max` of a `select`, threadgroup memory sized by a `const` local, a local variable named like another kernel's buffer, and several kernels whose constant structs share a binding.
Slang output converts a `constant uint& n` argument in `t += n`, which slangc rejected.
A number as the condition of `select`, as in Metal's `select(1, -1, bits & 4)`, is converted to `bool`, and Slang output writes a matrix cell at a dynamic column index.
