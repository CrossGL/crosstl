- Metal input reads a member whose type is a structure nested in another one, `auto twice(T v) -> T`, and an array
  whose length is the structure's own constant, `static constexpr constant int N = 6; float d[N];`.
- Metal input reads chains of methods that return their object, `c.add(1).mul(2).get()`, and references to it,
  `thread Chain& r = c.add(1);`.
- A write to the variable that a function chooses, `big(a, b) += 1.5` with `return a > b ? a : b;`, reaches it in every
  target. Where such a call was given to a reference parameter or named by a local reference, GLSL output wrote to a
  copy without a word. A call that cannot be written out, since the function changes something first, is refused.
