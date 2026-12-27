- Overloads of a template function that an argument contradicts, such as one that takes a vector where the call passes
  a number, are no longer chosen. PyTorch's `pos_from_thread_index` and MLX's `elem_to_loc` called one that Apple's
  compiler rejects.
- Metal input: members of a structure template that no `[[kernel, max_total_threads_per_threadgroup(n)]]` function uses
  are left out, as for `kernel`. MLX's convolution and matrix product kernels kept calls of functions that do not exist.
- Metal input: `Int<0>{}` added to a number is written as `0`. MLX's attention kernels got an initializer list there.
- Metal input: a combined comparison of values of a template type, `all((at >= 0) & (at < size))`, stays a vector.
  It was computed on numbers, which fails for vectors.
- Metal output: a call through a `visible_function_table` is refused. It was written as an aggregate of its arguments.
- `erf(x * M_SQRT1_2_F)` on `half` and `bfloat` computes in `float`, the type of the constant.
- GLSL output: `all`, `any` and `not` of comparisons that `&`, `|` or `^` combines take a boolean vector, not an
  integer one.
- Slang, SPIR-V and WGSL output: a `constant` reference to an enumeration no longer stops the translation with an
  internal error.
