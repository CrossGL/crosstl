GLSL avoids rounding values unpacked from binary16 words a second time, preserving signed canonical NaNs and reducing work in CUDA quantized matrix-vector kernels (#5488).
