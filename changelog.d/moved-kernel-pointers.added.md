CUDA, HIP and OpenCL C input: kernels may move their own pointer arguments (`*out++ = x`), and functions that take `T*&` move the pointer of their caller, on every target.
