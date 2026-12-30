CrossGL uses the declared integer width for `sizeof` of a fixed-base enum, its values and arrays, including CUDA and HIP input.
CUDA and HIP keep the unsigned 64-bit type of `sizeof` in arithmetic, comparisons and conditional expressions.
