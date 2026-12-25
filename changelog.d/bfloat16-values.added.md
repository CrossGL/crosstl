- WGSL and Slang output compute `bfloat16` values in `float`, rounded once per operation. Slang keeps the 16-bit layout
  of buffers; WGSL stores an element in a 32-bit word, as it does for `half`. Both were refused before.
- The Metal importer reads `bfloat` literals such as `1.5bf` anywhere, not only where a declaration gives their type.
