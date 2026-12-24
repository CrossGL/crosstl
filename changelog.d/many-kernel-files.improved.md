Metal files with many kernels translate faster to HLSL. In llama.cpp's `mul_mv.metal`, which has 123 kernels, two repeated searches took about a fifth of the time.
