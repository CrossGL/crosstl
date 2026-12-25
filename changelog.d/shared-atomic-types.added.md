- CrossGL programs may name atomic types for shared memory, as in `groupshared atomic_uint bins[16];`,
  `RWStructuredBuffer<atomic_int>` and structure members, for every target. Most targets refused them before.
  Slang output also accepts atomic functions on members of `groupshared` structures.
