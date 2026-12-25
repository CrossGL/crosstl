SPIR-V, WGSL and Slang output accept a pointer that may point into one of several buffers or be null, as in
`p = flag ? src0 : src1 + n` and `mask = flag ? src : nullptr`. The pointer becomes the number of the buffer and an
index, and each access chooses the buffer by its number. They refused such kernels. A pointer to a structure with a union reads the members of the union from their own bytes. A local union with members smaller than a word is written as words, and a pointer reaches the bytes of a local variable.
