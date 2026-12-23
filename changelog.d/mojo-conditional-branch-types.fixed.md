Mojo output converts the two values of `c ? a : b` to their common type, so
`c ? x : 0` with a `float` `x` compiles. It was written as
`x if c else Int32(0)`, which Mojo rejects.
