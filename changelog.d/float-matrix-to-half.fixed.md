- SPIR-V, WGSL and OpenGL output convert sums and products of `float` matrices to half matrices, such as
  `half2x4(a * scale)`. They refused them as operands of an unknown type.
