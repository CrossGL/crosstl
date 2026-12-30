- Several generic functions of one name in CrossGL are told apart as in C++: a call reaches the one whose parameters fit
  its arguments best, then the most specialized one. A call with a `vec2` took `T foo(T)` although `vec<T, N> foo(vec<T,
  N>)` stood beside it, without a word in GLSL, Metal, WGSL, Slang and CUDA output; HLSL and SPIR-V output refused it.
- Generic functions with parameters such as `vec<T, N>` are translated for every target, also for 8- and 16-bit elements.
