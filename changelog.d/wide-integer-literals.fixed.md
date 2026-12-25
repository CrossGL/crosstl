CUDA, HIP and OpenCL C input and CUDA, HIP, Slang and Rust output keep the 64 bits of an integer literal: `1ull << n` was computed in 32 bits, which gave a wrong value for `n` above 31.
