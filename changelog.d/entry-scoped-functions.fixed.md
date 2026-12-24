`crosstl.translate(path, target, entry_point="name")` and project entry points now work for WGSL, Slang, CUDA, HIP,
OpenCL C, Rust and Mojo, and SPIR-V output leaves out the functions the entry does not run, as the other targets do.
A function that only a global variable's initial value calls is kept (#1781).
