- HLSL output gives an operation on a floating and an integer operand a floating type whatever way the source spells
  the type. `x / 4 + u` with a CUDA `float x` and `unsigned int u` passed the whole sum to the unsigned-to-float
  helper, which truncated it.
