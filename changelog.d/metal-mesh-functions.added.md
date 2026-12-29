- Metal mesh functions translate in every usual form: the primitive count may be set at the end, by one thread, in a
  loop, more than once or behind a `return`, `set_indices` and single `set_index` calls may be mixed, and functions and
  templates may take the mesh object. HLSL, GLSL, SPIR-V, Slang and WGSL output sets the count first and writes whole
  index vectors; memory shared by the group is only used where a function leaves it no other way.
- Metal mesh and object functions can read `threads_per_threadgroup`, `threadgroups_per_grid` and `threads_per_grid` in
  HLSL, Slang, GLSL and WGSL output.
