- Rust output keeps `precise` arithmetic of `float` and `double` scalars and vectors. Each operation is written as a
  SPIR-V instruction with the `NoContraction` decoration through rust-gpu's inline assembly. It used to refuse every
  `precise` function, and still refuses those with matrix, `half` or `%` arithmetic.
- Rust output computes `exp`, `log`, `pow`, `sin`, `cos`, `tan`, `round` and the inverse and hyperbolic functions of
  `double` values with the binary64 helpers.
- Rust output writes `packDouble2x32` and `unpackDouble2x32`, without 64-bit integers.
