A signed `n[f(i)] += v` or `n[f(i)]++` that is a statement evaluates `f(i)` once in Metal, HLSL, Slang, Mojo, OpenCL and
SPIR-V output. It ran twice when the program's function had the name of a built-in one, such as `select`, and was
refused otherwise (#6551).
