OpenCL C kernels keep their argument list in CUDA, HIP and Mojo output, where buffers and values became module-scope
resources that those kernels cannot read. Helper pointers into `__local` memory, the address of a variable in Mojo, and
CUDA and HIP atomics on `volatile` buffers compile as well.
