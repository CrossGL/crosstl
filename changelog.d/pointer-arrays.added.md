SPIR-V, WGSL and Slang output accept a local array of pointers, `device const float* rows[8]`, whose elements point
into one buffer or variable. It becomes an array of indices. They refused it, or read the wrong element.
