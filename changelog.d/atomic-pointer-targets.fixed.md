The CUDA, HIP, OpenCL C and Metal importers name the element an atomic
changes when the source passes a pointer (`atomicAdd(hist + bin, 1)`,
`atomic_inc(counter)`), and Metal atomics on a structure in a buffer change
the buffer and not a copy of the structure.
