Metal now runs the memory fence for a CUDA warp exchange outside a branch taken by only part of the threadgroup. Reads and writes stay on their original side of the barrier (#5482).
