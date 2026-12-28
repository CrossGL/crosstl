Lists of `bfloat16` values keep their values in HLSL output, which rounded each element to an integer. Constant arrays
of `half` and `bfloat16` translate to GLSL, and a call finds the overload for `bfloat16_t` when its argument's type is
spelled `bfloat`.
