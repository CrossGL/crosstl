CUDA, HIP, Metal, OpenCL C, Slang, Rust, Mojo and HLSL programs may declare a type under any CrossGL keyword their own
compiler accepts as a name, such as `struct hull` or `struct sampler2D`. Most of the 200 or so keywords made the import
fail; the type is now renamed (`hull_`).
