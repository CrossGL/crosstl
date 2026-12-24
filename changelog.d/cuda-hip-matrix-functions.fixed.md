CUDA and HIP output now defines `determinant`, `outerProduct` and
`matrixCompMult`, and the matrix operators with a scalar (`m + 1.0`, `1.0 / m`),
the componentwise `m / n`, and `==` and `!=`. These were called or used without a
definition, so the output did not compile. A program now carries only the matrix
types and functions that it uses, instead of about 3,500 lines of helpers.
