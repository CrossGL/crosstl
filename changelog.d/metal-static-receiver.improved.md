Skip local type and scope scans when folding Metal static constants used only through a type name, such as those in MLX’s fused matrix multiplication kernels.
