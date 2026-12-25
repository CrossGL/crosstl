Buffers of `bool` translate to Rust and OpenCL C, which store them as bytes, and structures with `bool` members in buffers of CUDA, HIP and Metal programs keep the layout of the host in every target.
