- A Metal helper template no longer takes the `T` of its caller when its arguments have another type: `T(half_of(n, 2))`
  of an `int n` divided as `float` in HLSL, GLSL, SPIR-V and Slang, which gave wrong values.
- An integer constant takes the type of the other arguments of a Metal template: `ceil_div(rows, WIDTH)` of a `uint`.
- Types that a structure names by a condition or by another structure's alias, as PyTorch's reductions have for their
  accumulators, become concrete, also where a template's constraint compares enumerators or uses `>` in parentheses.
- An array extent such as `uint(1024) / 32` has a value.
