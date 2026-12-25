CUDA and HIP input reads local variables that point or refer to an array, `int (*row)[3] = m;` and `float (&r)[2] = s.m[1];`.
