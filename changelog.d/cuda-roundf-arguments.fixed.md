CUDA and HIP now convert aliased arguments to float before calling `roundf`, `floorf`, `ceilf` and `fabsf`, and honor exact user overloads of these functions in globally qualified calls.
