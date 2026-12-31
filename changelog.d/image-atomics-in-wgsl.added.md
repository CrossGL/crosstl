- WGSL output supports image atomic `add`, `min`, `max`, `and`, `or` and `xor` when the program discards the old value.
  These operations require naga's `atomic` access and the wgpu `TEXTURE_ATOMIC` feature. Exchange and compare-exchange
  still require a storage buffer.
