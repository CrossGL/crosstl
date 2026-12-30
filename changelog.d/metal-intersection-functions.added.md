- Metal kernels that trace with an `intersection_function_table` are translated to HLSL, GLSL, SPIR-V, WGSL and Slang.
  The inline ray query calls the file's `[[intersection(...)]]` functions for bounding boxes and non-opaque triangles,
  with the ray's payload and the buffers of the table.
- `size()` of a table of functions is read in programs whose structures have methods.
