- Metal functions that take a value as a type, `template <typename T, bool flip = false> void f(T a, bool_constant<flip>)`,
  get the value that the call passes with `metal::true_type{}`, `metal::is_same<T, float>{}` or an alias such as
  `Int<4>{}`. Some calls got the default of the parameter instead, without an error.
- Objects of `metal::integral_constant` are read as their value in expressions, such as a stride `i * step`.
