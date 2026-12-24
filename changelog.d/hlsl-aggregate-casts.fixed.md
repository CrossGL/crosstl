HLSL input fills every element of an array or struct from a scalar cast to it,
such as `(float[3])x` or `(S)x`, and converts a vector or array element by
element. Every target gave the scalar to the first element and zero to the
others.
