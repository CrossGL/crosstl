SPIR-V, Rust, Mojo and WGSL output computes `dot` of integer vectors as the sum
of the integer products. SPIR-V and Rust refused it, Mojo called a `Float32`
function, and WGSL computed it in `f32`, which rounds results above 2^24.
