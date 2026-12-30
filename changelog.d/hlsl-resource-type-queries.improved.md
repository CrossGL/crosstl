HLSL generation resolves an array element type once when checking whether a parameter is a resource. This reduces repeated type lookups in kernels with many parameters.
