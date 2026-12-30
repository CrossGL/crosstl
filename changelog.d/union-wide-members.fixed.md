- Unions with 64-bit members, such as `union { ulong whole; struct { uint low, high; } halves; }`, translate to HLSL,
  GLSL, SPIR-V, WGSL, Slang, Rust and Mojo. So do unions whose alignment is less than their size, such as `union {
  float f[4]; struct { float x, y, z, w; } s; }`, when functions take, return or copy them, and unions with a starting
  value, for which the HLSL output was invalid. GLSL output passes unions by reference.
