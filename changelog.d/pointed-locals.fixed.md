- `f(*p, a)` with `thread S* p = &a;` gives both parameters one variable in every output. Vulkan, WGSL and Slang
  output worked on two copies, and Vulkan and WGSL refused `f(*p)` for a number.
- A block that declares another `a` no longer takes over what a pointer to the outer `a` stores. All outputs without
  pointers wrote `*p = 5` as `a = 5` there, for Metal, CUDA, HIP and OpenCL C input.
- A helper may read the bytes of two structures that have one name in nested blocks. Every output without pointers
  refused such a kernel.
