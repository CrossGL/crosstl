SPIR-V output binds a kernel parameter `array<S>` of a structure type as one
storage buffer. It was declared as an unsized array of buffers, so HIP kernels
with a pointer to a structure read and wrote the wrong memory.
