CUDA and HIP output copies a compute built-in parameter that the kernel writes to, such
as `id.x += 1` for `uint3 id : SV_DispatchThreadID`, into a local variable. The output
assigned to `(blockIdx.x * blockDim.x + threadIdx.x)`, which is not valid C++, and
later reads ignored the write.
