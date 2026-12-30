Translation of CUDA kernels with warp operations skips parts of loops that
cannot contain a jump when checking which threads reach a barrier.
