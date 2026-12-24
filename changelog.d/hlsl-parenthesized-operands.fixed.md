HLSL input reads `(a) + b`, `(a) - b`, `(v[1]) + (v[0])` and `(a)++` as the
operations they are when `a` is a variable. It took them for a cast of `+b` to
a type `a`.
