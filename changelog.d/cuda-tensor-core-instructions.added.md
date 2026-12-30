CUDA programs that multiply matrices with the tensor core instructions `mma.sync` and `ldmatrix.sync` in inline assembly now
translate to every target, with 8-bit integers, `half` and `bfloat16`. The quantized matrix products of candle do.
