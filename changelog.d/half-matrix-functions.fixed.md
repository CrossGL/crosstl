Slang output writes half-precision matrices and their `outerProduct`, `matrixCompMult` and `inverse`, which it
refused. SPIR-V, WGSL and GLSL output round the `outerProduct` and `matrixCompMult` of half operands.
