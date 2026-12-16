HLSL, Slang and Metal output now write valid declarations for storage buffers
whose element type is an array (including OpenCL `float8` and `float16`
buffers): HLSL and Slang wrap the element array in a helper struct and index its
`.v` member, while Metal spells the buffer pointee as `array<T, N>`. Before,
the array suffix ended up inside the resource type or before the pointer, which
DXC, slangc and the Metal compiler rejected (#5307).
