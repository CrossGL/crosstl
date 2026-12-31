- Metal's structured bindings, `auto [a, b] = f();`, are read: of structures, arrays, `metal::array` and vectors, by
  value and by reference, also in the headers of loops and conditions. Indexed references keep the element selected at
  declaration. Calls that return references are diagnosed when their result would otherwise be copied.
