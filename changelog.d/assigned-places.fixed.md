- A CrossGL or Metal assignment or prefix increment that is itself written, referenced or passed by reference, such as
  `(x += 2) *= 3`, `grow(x = 4)` and `++++x`, changes the object once for each step and writes to the object itself.
- Slang output keeps the effect of an index: `a[1 + i++]` was written `a[1 + ++i]` and read the next element.
- SPIR-V output evaluates the subscripts of one access from left to right: `a[n++][n]` used `n` before its step.
