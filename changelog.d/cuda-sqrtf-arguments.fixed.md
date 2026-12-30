CUDA and HIP convert aliased arguments to float before `sqrtf` and `__fsqrt_rn` and honor exact global `sqrtf` overloads, including those made visible through a using-declaration.
