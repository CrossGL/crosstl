Literals such as `1e40`, which are infinite as `float`, no longer give invalid SPIR-V, WGSL or Rust, and GLSL output converts integer literals of more than 32 bits where a `float` or `int` is wanted.
