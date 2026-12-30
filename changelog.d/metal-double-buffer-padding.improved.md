Metal can now pad CUDA and HIP double buffers with an explicit cast of zero, including negative floating-point zero. This enables Candle's one- and two-dimensional im2col kernels.
