CUDA, HIP and Rust output read the members of a Metal kernel's `constant T&` at the bytes Metal gives them. A `float` after a `float3` was read 4 bytes too early.
