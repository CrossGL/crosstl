CUDA loads into the words of a matrix fragment can translate after the load
has been expanded into its caller. A leftover copy of the operation no
longer blocks a compute entry point from using warp shuffles.
