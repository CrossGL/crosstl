A local that starts from an outer variable of the same name, as in `int v = v + 1;`, reads the outer one in SPIR-V and OpenCL C output, and in HLSL, Metal, CUDA, HIP and Slang output from WGSL.
