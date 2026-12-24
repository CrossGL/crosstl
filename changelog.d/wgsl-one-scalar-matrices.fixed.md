- WGSL output accepts a one-scalar matrix constructor such as `mat2(f(x))` whose argument calls a function, has a side
  effect or is a `bool`, and evaluates it once. It was refused.
