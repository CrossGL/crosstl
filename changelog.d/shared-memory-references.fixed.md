HLSL output of a Metal kernel no longer copies a `threadgroup` array or structure that a function takes by reference. On Direct3D each thread wrote its copy back over the values of the others, as in candle's reductions.
GLSL output translates kernels that declare `threadgroup` arrays of the same name in separate blocks.
