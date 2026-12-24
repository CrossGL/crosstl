WGSL, Mojo, Rust and SPIR-V output writes the conversions between `bool` and
numbers that HLSL, Slang, Metal, CUDA, HIP and OpenCL leave implicit, such as
`if (flags & 4)`, `count + (x > 1)` and `bool set = flags & 4`. HLSL output no
longer reduces the sum of two `bool` values to 0 or 1, and GLSL and Slang output
convert a `bool` array index to `int`.
