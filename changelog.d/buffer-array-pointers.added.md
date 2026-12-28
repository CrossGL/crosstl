Pointers into a buffer of an array, such as `args.params[t] + offset` in PyTorch's Metal optimizer kernels, translate to
HLSL, GLSL, Slang and SPIR-V, also where a function takes such a pointer and where the array's index is only known at
run time.
