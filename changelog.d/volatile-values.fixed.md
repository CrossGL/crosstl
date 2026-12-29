GLSL and OpenCL C output accepts functions that take a `volatile` number by value, as PyTorch's `safe_mod` does, and OpenCL C output accepts `volatile` locals. Both were refused.
