WGSL output divides a matrix by a matrix, and takes operands with side effects, such as function calls, and integer
scalars in matrix arithmetic, `matrixCompMult` and `outerProduct`. Each operand is evaluated once.
