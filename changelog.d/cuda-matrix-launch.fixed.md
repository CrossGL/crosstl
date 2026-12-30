CUDA matrix instructions now reject an explicit block size that would leave
a partial 32-thread warp. Kernels without a specified launch size still
take their block size from the host.
