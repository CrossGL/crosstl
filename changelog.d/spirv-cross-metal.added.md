- Metal that SPIRV-Cross writes: its `spvUnsafeArray` structure for arrays, buffers that end in `T data[1]`, template
  parameters with a default like `typename Selector<F>::H`, and helpers with `__attribute__((always_inline))`.
- Metal's pull-model interpolation, `interpolant<T, P>`, is read as `interpolateAtSample`, `interpolateAtCentroid` and
  `interpolateAtOffset`.
- Metal's `atomic_fetch_min_explicit` and `atomic_fetch_max_explicit` through `(device atomic_int*)` on a buffer of `uint`.
