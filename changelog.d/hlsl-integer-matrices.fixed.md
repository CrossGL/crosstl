HLSL output keeps the element order of `int2x2`, `uint3x2` and `bool2x2`
constructors, which it transposed. HLSL input converts an integer matrix that is
stored in a `float2x2`, and reads comparisons in a boolean matrix initializer.
