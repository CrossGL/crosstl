WGSL and Slang output of a file with several kernels gives each kernel its own buffers, textures and values. Kernels of a
CUDA, HIP or OpenCL C file that number their parameters alike, or name different parameters alike, were refused, and in
WGSL output a Metal kernel that binds `a` and `o` the other way round than the kernel before it used the wrong buffer.
