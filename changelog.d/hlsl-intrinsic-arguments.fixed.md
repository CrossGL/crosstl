HLSL input: arguments that HLSL converts implicitly in an intrinsic call, as in `lerp(1, x, 0.25)` or `dot(v, 1)`,
are converted in the output. `asfloat(asint(x))` no longer loses its conversion, `sign(x) / 2` stays an integer
division, `firstbithigh` and `countbits` keep their unsigned result, and `(float)v` takes the first component.
`select` takes a scalar value beside a vector condition, and `and` and `or` have a boolean result type.
