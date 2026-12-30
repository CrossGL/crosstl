`T()`, `float()` and `unsigned int(x)` in CUDA and HIP sources now give valid code in every backend. HLSL and GLSL
output held constructors without arguments, which their compilers reject.
