- Metal: `matrix<float, 3, 2>` is read as `float3x2`, also at the parameters of a function template. SPIR-V and GLSL
  output refused it.
- Metal: a call of a static member function is matched to its overloads through type aliases of other structures
  (`typedef typename Frag::frag_type frag_type;`), and `Tile<T>::Frag_t::add(a, b)` finds the function of the structure
  that the alias names. MLX's `fp_quantized.metal` is translated now.
- Metal: a template that CrossGL cannot carry no longer refuses a program that only calls another overload with a
  different number of arguments.
