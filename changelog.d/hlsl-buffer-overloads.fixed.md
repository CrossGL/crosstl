HLSL output keeps overloads apart that take buffers of `bfloat16_t`, `float16`
and `uint16_t`, which it stores as the same type. It refused them.
