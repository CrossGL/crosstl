A `let` or `auto` local takes the type of its scalar or vector initializer before the translation passes run. WGSL and
Metal output no longer drop `all` and `any` of a test on such a vector, WGSL and OpenGL accept `let d = a < b` on
vectors, and SPIR-V output accepts a value read from a structured buffer that way as a matrix divisor.
