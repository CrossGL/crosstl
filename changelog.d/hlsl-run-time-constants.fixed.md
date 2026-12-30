- HLSL's `static const` variables that read a constant buffer, as in `static const float2 texel = 1.0 / size;`, get
  their values where an entry point starts, for every target. Metal, GLSL and Slang output was invalid, and HLSL
  output declared variables before the buffers that they read.
  Rust output also initializes read-only statics from the bound buffers.
