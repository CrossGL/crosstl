WGSL output, and GLSL ES output with it, takes a `switch` label past the range of an `int`, such as 4294967295 for a `uint` selector. WebGL output takes a `switch` on a 64-bit integer.
