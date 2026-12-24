An initializer list may leave out its inner braces, as in `P p = {1.0, 2.0, 3.0}` for `struct P { float a; float2 b; }`. HLSL, GLSL and WGSL output refused such a list, and SPIR-V output gave `b` the value `(2.0, 2.0)`.
Rust and Mojo output write structure lists as constructor calls, so they compile.
In Metal, CUDA and HIP sources a list with fewer values than the type has members sets the others to zero in every output, `float3{x}` included.
