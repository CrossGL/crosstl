CUDA and HIP input reads `memset` and `memcpy` of whole elements in device code, also `memcpy(&u, &f, sizeof(u))` for the bits of a value, and `sizeof x` without parentheses.
