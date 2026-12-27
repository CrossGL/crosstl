- Metal: a function that returns a pointer parameter keeps the offset its caller passed. `same(values + 3)[1]` read
  `values[1]` in HLSL output and was refused in GLSL, SPIR-V and WGSL output.
- Metal: functions that return a pointer into constant memory (`constant float* row(...)`) are read at file scope, and
  Metal output no longer returns them as pointers into device memory.
