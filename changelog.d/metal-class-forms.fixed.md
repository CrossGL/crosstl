- Metal input reads a member whose type is a structure nested in another one, `auto twice(T v) -> T`, and an array
  whose length is the structure's own constant, `static constexpr constant int N = 6; float d[N];`.
- Metal input reads chains of methods that return their object, `c.add(1).mul(2).get()`, and references to it,
  `thread Chain& r = c.add(1);`.
- A write to the variable that a function chooses, `big(a, b) += 1.5` with `return a > b ? a : b;`, reaches it in every
  target. Where such a call was given to a reference parameter or named by a local reference, GLSL output wrote to a
  copy without a word. A call that cannot be written out, since the function changes something first, is refused.
- Static constants of a structure, `static constant constexpr int N = 2;`, take no place in a value any more. CUDA, HIP
  and Mojo output declared a field for each, which moved the other members in a buffer, HLSL output read constant
  buffers at the wrong bytes, and SPIR-V and OpenCL C output refused such a structure in a constant buffer.
- Metal input reads a structure specialized for one type that has members of its own, `template <> struct Cell<int> {
  int value; int extra[2]; };`, and types named with their keyword, `const device struct Ray* rays` or `typedef struct
  Ray ray_t;`. A typedef that repeats one of Metal's own, `typedef unsigned int uint;`, is left out. Random123's Metal
  kernels translate to every target.
- A parameter or local that is `volatile` through a scalar alias, `volatile const u32 x`, is read, and Metal output
  keeps the qualifier.
- A Metal source that stops with `#error` unless the host defines a macro is translated with the macros it is given, and
  `__METAL_MACOS__` is defined unless the host defines `__METAL_IOS__`.
- GLSL and Metal output rename a variable with the name of a structure that is used after it.
