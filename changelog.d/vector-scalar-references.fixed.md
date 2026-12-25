CUDA output multiplies a vector by a scalar that the kernel takes by reference, `v * scale` with `constant float& scale` in Metal, with a function, since CUDA's vector types have no operators.
