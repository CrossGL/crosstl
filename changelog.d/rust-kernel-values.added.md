- Rust output passes the plain values of a CUDA, HIP, OpenCL or CrossGL kernel in one uniform block, as the HLSL, Metal,
  SPIR-V, Slang and WGSL outputs do, and lays out constant blocks whose members have the types `f32`, `i32`, `u32` and
  `f64`. It refused both.
- Rust output reads structures with padding, `bool` members, arrays and matrices from constant blocks at their std140,
  std430 or HLSL offsets, and reads whole arrays of up to 64 elements. It refused them.
