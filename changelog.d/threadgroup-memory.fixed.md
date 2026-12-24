Threadgroup variables of Metal kernels stay shared by the threadgroup in CUDA,
HIP and Rust output, which declared a private copy for every thread, and Mojo
output accepts single shared values. A `threadgroup T&` argument becomes such a
variable on every target without threadgroup arguments.
