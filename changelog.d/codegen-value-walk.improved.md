Skip unset fields earlier when scanning shader definitions for code generation, reducing CPU time on large CUDA kernels without changing traversal order.
