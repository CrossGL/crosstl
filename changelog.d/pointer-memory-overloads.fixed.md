- Metal functions of one name whose parameters differ only in the memory of a pointer or a reference, or in its `const`,
  such as `at(device const float*)` and `at(constant float*)`. Vulkan, WGSL and Slang output refused them, and HLSL and
  CUDA output defined one function twice.
- A number passed to one of several functions in HLSL output, as in `f(-1)` beside `f(int)` and `f(uint)`, was ambiguous
  for DXC, and so was a `bool`. Slang output passed 8-bit numbers to `f(uint)` where Metal calls `f(int)`.
- A constant local array passed to a pointer parameter was declared with `let` in WGSL output, which has no address.
