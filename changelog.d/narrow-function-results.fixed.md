OpenGL output rounds arithmetic on the result of `min`, `max`, `clamp`, `dot` and `ldexp` of half numbers to half
precision, and SPIR-V and WGSL output accept `inversesqrt` of a half beside other halves.
