WGSL output accepts more Metal kernels: `fabs`, a `simd_max` of a `select`, threadgroup memory sized by a `const` local, a local variable named like another kernel's buffer, and several kernels whose constant structs share a binding.
Slang output converts a `constant uint& n` argument in `t += n`, which slangc rejected.
