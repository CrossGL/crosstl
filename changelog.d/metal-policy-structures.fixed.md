- A Metal helper that a structure of static functions calls only once a template names it, as `Pad::source(x)` in
  `near<Pad, T>` does, becomes a concrete function, so more of PyTorch's grid sampler reaches HLSL, GLSL and SPIR-V.
- A call of a Metal template whose arguments call other templates, `mix(at<Pad>(x), at<Pad>(y), t)`, finds its types.
- A function that only an explicit specialization calls stays in the program.
- A comment with the name of a library function, such as `floor(x/y), this`, no longer hides that function.
- A list in braces, as in `within({x, y}, size)`, takes the type that a later argument gives the Metal template.
