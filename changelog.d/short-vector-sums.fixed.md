HLSL output adds every component of `a + b + c` for `u16vec2` and other vectors of 16-bit integers from GLSL. It converted `a + b` with `uint(...)`, which keeps the first component only.
