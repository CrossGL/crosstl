CUDA and HIP output knows the type of an assignment used as a value: `max(3, (x = y))` on integers calls the integer
`max` instead of `fmaxf`, and `(x = 4) + w` is no longer refused. A swizzle assignment such as `(v.yx = e).x`, also in
a `for` clause, is written as one expression that compiles, and a HIP call that copies an `inout` swizzle evaluates its
index once (#6332).
