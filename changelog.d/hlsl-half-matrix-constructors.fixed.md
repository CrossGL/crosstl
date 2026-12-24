HLSL output now fills half-precision matrices by column, as it does `float` ones. `half2x2(a, b)` in a Metal
source gave the transposed matrix, `half3x3(s)` set every element to `s` instead of the diagonal, and arithmetic
on an element of such a matrix was refused. Slang output refused half matrices and now writes them.
