CUDA and HIP output of `fminf(x, 1)` stays a `float` function, and calls such as `erff(x * M_SQRT1_2)` inside a structure's functions are computed in `float`.
