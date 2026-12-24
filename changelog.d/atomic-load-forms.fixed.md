Metal's `atomic_load_explicit` and `atomic_store_explicit` translate to Slang,
CUDA and HIP, which refused them. An atomic load from a read-only buffer,
`const device atomic_int*`, is a plain read in GLSL, HLSL, Slang and WGSL output.
Slang output also takes the signed value of an atomic on unsigned memory.
