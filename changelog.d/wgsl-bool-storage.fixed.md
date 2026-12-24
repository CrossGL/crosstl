- WGSL output stores the `bool` values of storage buffers, and of Metal's `constant bool&` arguments, as `uint`, because
  WGSL cannot share a `bool` with the host. It wrote `array<bool>`, which is an error.
- WGSL output converts a comparison that is stored in a numeric variable or buffer: `counts[i] = i != 3;`.
- WGSL output converts `l & 3` of a `uint` where an `int` is needed.
