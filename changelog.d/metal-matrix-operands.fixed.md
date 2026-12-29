- Metal output converts both operands of a matrix operator to one element type. `m * h` with a `half`, products of a
  `float3x3` with an `int3` or a `half3` and a `half3x3` stored in a `float3x3` were written as they were, and Metal
  compiles none of them
