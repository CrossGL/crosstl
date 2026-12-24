- Slang output computes `exp`, `log`, `pow`, `sin`, `cos`, `tan` and the inverse and hyperbolic functions of `double`
  values, as GLSL, SPIR-V and HLSL output do, with the binary64 helpers. It refused them, because slangc has no 64-bit
  form of them.
