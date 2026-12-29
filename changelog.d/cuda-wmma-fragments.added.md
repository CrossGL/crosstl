CUDA input imports whole WMMA fragments for half and bfloat16 matrix products with float accumulation, retaining the tile shape, row and column orders, and the host's launch size.
