Metal helper functions that take a pointer to a structure (`void move(device P* p)`), and functions that only return a
pointer (`device P* at(device P* p, uint i)`), now translate to HLSL, GLSL, SPIR-V, WGSL, Slang and CUDA where the
structure's buffer is laid out differently there. They were refused.
