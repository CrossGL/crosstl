- A threadgroup array whose size is a conversion, `threadgroup float shared[uint(1024) / LANES]`, can become a global
  where a program also reads its buffers as other types, so PyTorch's reductions reach HLSL and GLSL.
- A Metal structure that is specialized for both `char` and `int8_t` keeps the two apart, as C++ does.
- A member type of a specialized Metal structure can be `metal::vec<float, 2>`, not only `float2`.
